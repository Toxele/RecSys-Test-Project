from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMRanker
from mlflow import MlflowClient
from mlflow.entities import Param

from recsys.baseline import paired_interval, rank_predictions
from recsys.baseline_data import FEATURE_SETS
from recsys.benchmarks.training import lightgbm_values, sample_negatives
from recsys.error_analysis.features import BLOCKS, KEYS, build, source_scores
from recsys.expanded.config import write_json
from recsys.expanded.pools import coverage
from recsys.expanded.resources import measure
from recsys.integration.data import CHEAP_COLUMNS, Data, load_config
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import group_sizes


def config() -> dict:
    return tomllib.loads(
        Path("configs/experiments/error_analysis.toml").read_text(encoding="utf-8")
    )


def prepare(data: Data, cfg: dict) -> None:
    root = Path(cfg["output_dir"])
    signature = {
        "feature_source": hashlib.sha256(
            Path("src/recsys/error_analysis/features.py").read_bytes()
        ).hexdigest(),
        "window": cfg["feature_days"],
    }
    for day in data.cfg["train_days"] + cfg["validation_days"]:
        directory = root / str(day)
        directory.mkdir(exist_ok=True)
        marker = directory / "features.complete.json"
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf-8"))["signature"] != signature:
                raise ValueError("Diagnostic features changed")
            continue
        for required in [
            data.root / str(day) / "pool_als_1.complete.json",
            data.root / str(day) / "lookup_als.parquet",
        ]:
            if not required.exists():
                raise ValueError("Frozen candidate cache is missing; regeneration is disabled")
        output = directory / "features.parquet"
        if not output.exists():
            q = pl.read_parquet(data.raw.legacy / str(day) / "scored_queries.parquet")
            events = pl.read_parquet(data.raw.legacy / str(day) / "user_history.parquet")
            pool = data.pool(day, "als", True, 300)
            with measure(root, "additional_features", day=day) as cost:
                result = build(events, q, pool, data.raw.catalog, day, cfg["feature_days"])
                result.write_parquet(output)
            print(f"Feature cache day={day}, {cost['seconds']:.1f}s", flush=True)
        write_json(
            marker, {"signature": signature, "day": day, "max_input_allowed_us": day * 86400000000}
        )


def extras(data: Data, root: Path, day: int, name: str, candidates: pl.DataFrame) -> pl.DataFrame:
    if name == "als_scores":
        source = pl.read_parquet(data.raw.source_path(day, "implicit_als"))
        return source_scores(source, candidates)
    return pl.read_parquet(root / str(day) / "features.parquet").select(*KEYS, *BLOCKS[name])


def run() -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    root.mkdir(exist_ok=True)
    if not (root / "ranking.complete.json").exists():
        raise ValueError(
            "Complete diagnostics and register the hypothesis selection before fitting"
        )
    if not (root / "hypotheses.json").exists():
        raise ValueError("Hypothesis table is required before model fitting")
    files = [
        Path("configs/experiments/error_analysis.toml"),
        *Path("src/recsys/error_analysis").glob("*.py"),
    ]
    manifest = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    write_json(root / "source_manifest.json", manifest)
    for p in files:
        destination = root / "source" / p
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, destination)
    data = Data(load_config())
    baseline_dir = data.root / "models" / cfg["baseline_model"]
    reference = json.loads((baseline_dir / "model.json").read_text(encoding="utf-8"))
    spec = reference["spec"]
    if spec["limit"] != 300 or spec.get("cascade") or spec["family"] != "als" or not spec["memory"]:
        raise ValueError("Unexpected fixed-candidate baseline")
    prepare(data, cfg)
    baseline = pl.read_parquet(baseline_dir / "validation_metrics.parquet")
    results = [json.loads((baseline_dir / "result.json").read_text(encoding="utf-8"))]
    results[0] = {
        "name": "baseline",
        **{
            k: results[0][k]
            for k in ["ndcg_10_positive", "candidate_recall", "oracle", "fit_seconds"]
        },
    }
    tracking = MlflowClient(tracking_uri=data.raw.config.tracking_uri)
    experiment = tracking.get_experiment_by_name(cfg["name"])
    eid = experiment.experiment_id if experiment else tracking.create_experiment(cfg["name"])
    training_signature = None
    for name in cfg["experiments"]:
        directory = root / "models" / name
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "result.json").exists():
            results.append(json.loads((directory / "result.json").read_text(encoding="utf-8")))
            continue
        columns = [*reference["columns"], *BLOCKS[name]]
        parts = []
        for day in data.cfg["train_days"]:
            targets = pl.read_parquet(data.raw.legacy / str(day) / "targets.parquet")
            frame = data.pool(day, "als", True, 300).select(
                *KEYS, pl.col("score").alias("retrieval_score"), *CHEAP_COLUMNS[1:]
            )
            frame = frame.join(
                targets.with_columns(pl.lit(1).alias("label")), on=KEYS, how="left"
            ).with_columns(pl.col("label").fill_null(0))
            frame = frame.join(targets.select("request_id").unique(), on="request_id", how="semi")
            sampled = sample_negatives(frame, data.cfg["negative_count"], cfg["seed"], hard=False)
            lookup = pl.read_parquet(data.root / str(day) / "lookup_als.parquet").select(
                *KEYS, *FEATURE_SETS["no_week"]
            )
            sampled = sampled.join(lookup, on=KEYS).join(
                extras(data, root, day, name, sampled),
                on=KEYS,
            )
            parts.append(sampled.select(*KEYS, "label", *columns))
            del frame, targets, sampled, lookup
        train = pl.concat(parts).sort("request_id", "item_id")
        key_hash = hashlib.sha256(
            train.select(*KEYS, "label").hash_rows(seed=42).to_numpy().tobytes()
        ).hexdigest()
        if training_signature is not None and key_hash != training_signature:
            raise ValueError("Feature ablation changed training rows")
        training_signature = key_hash
        if (
            train.height != reference["train_rows"]
            or int(train["label"].sum()) != reference["positive_rows"]
        ):
            raise ValueError("Training population differs from frozen baseline")
        if train.select(pl.any_horizontal(pl.all().is_null()).any()).item():
            raise ValueError("Missing feature value")
        values = lightgbm_values(train, columns, reference["categories"])
        parameters = reference["parameters"]
        model = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=10, **parameters)
        with measure(root, "fit_model", model=name) as cost:
            model.fit(
                values,
                train["label"].to_numpy(),
                group=group_sizes(train),
                feature_name=columns,
                categorical_feature=[columns.index(c) for c in reference["categories"]],
            )
        model.booster_.save_model(str(directory / "model.txt"))
        info = {
            "columns": columns,
            "categories": reference["categories"],
            "parameters": parameters,
            "train_rows": train.height,
            "training_row_signature": key_hash,
            "cost": cost,
            "base_model": cfg["baseline_model"],
        }
        del train, parts, values
        metric_parts, upper_parts, daily = [], [], []
        for day in cfg["validation_days"]:
            frame = data.frame(day, spec)
            expected = frame.select(KEYS)
            frame = frame.join(
                extras(data, root, day, name, frame),
                on=KEYS,
            )
            if frame.height != expected.height or frame.select(KEYS).is_duplicated().any():
                raise ValueError("Feature ablation changed validation candidates")
            scores = model.booster_.predict(
                lightgbm_values(frame, columns, reference["categories"]),
                num_threads=parameters["n_jobs"],
            )
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite score")
            ranked = rank_predictions(frame, scores)
            q = pl.read_parquet(data.raw.prepared / str(day) / "queries.parquet")
            t = pl.read_parquet(data.raw.prepared / str(day) / "targets.parquet")
            metrics = query_metrics(q, t, ranked)
            if metrics["relevant_items"].sum() != t.height:
                raise ValueError("Target denominator changed")
            ranked.filter(pl.col("rank") <= 10).write_parquet(directory / f"{day}_top10.parquet")
            metrics.write_parquet(directory / f"{day}_metrics.parquet")
            metric_parts.append(metrics)
            upper_parts.append(coverage(t, data.pool(day, "als", True, 300), 300))
            daily.append({"day": day, **summarize_metrics(metrics)})
        metrics = pl.concat(metric_parts)
        metrics.write_parquet(directory / "validation_metrics.parquet")
        pl.DataFrame(daily).write_csv(directory / "daily.csv")
        interval = paired_interval(
            baseline.filter(pl.col("relevant_items") > 0),
            metrics.filter(pl.col("relevant_items") > 0),
            cfg["seed"],
        )
        upper = pl.concat(upper_parts)
        result = {
            "name": name,
            **summarize_metrics(metrics),
            "candidate_recall": upper["candidate_recall"].mean(),
            "oracle": upper["oracle_ndcg_10"].mean(),
            "fit_seconds": cost["seconds"],
            **interval,
        }
        if (
            abs(result["candidate_recall"] - results[0]["candidate_recall"]) > 1e-12
            or abs(result["oracle"] - results[0]["oracle"]) > 1e-12
        ):
            raise ValueError("Fixed-pool experiment changed retrieval coverage")
        run = tracking.create_run(eid, tags={"mlflow.runName": name})
        info["run_id"] = run.info.run_id
        write_json(directory / "model.json", info)
        write_json(directory / "result.json", result)
        tracking.log_dict(run.info.run_id, info, "model.json")
        tracking.log_dict(run.info.run_id, cfg, "config.json")
        tracking.log_artifact(run.info.run_id, str(directory / "model.txt"))
        tracking.log_artifact(run.info.run_id, str(root / "source_manifest.json"))
        tracking.log_batch(
            run.info.run_id, params=[Param(k, str(v)) for k, v in parameters.items()]
        )
        for key in ["ndcg_10_positive", "candidate_recall", "oracle", "delta_ndcg_10"]:
            tracking.log_metric(run.info.run_id, key, result[key])
        tracking.set_terminated(run.info.run_id)
        results.append(result)
        print(json.dumps(result), flush=True)
    pl.DataFrame(results).write_csv(root / "model_comparison.csv")
    write_json(
        root / "training.complete.json",
        {"models": cfg["experiments"], "fixed_candidates": True, "control_read": False},
    )


if __name__ == "__main__":
    run()
