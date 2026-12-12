from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMRanker
from mlflow import MlflowClient

from recsys.als_features.factors import FEATURES, KEYS, config
from recsys.baseline import paired_interval, rank_predictions
from recsys.baseline_data import FEATURE_SETS
from recsys.benchmarks.training import lightgbm_values, sample_negatives
from recsys.expanded.config import write_json
from recsys.expanded.pools import coverage
from recsys.expanded.resources import measure
from recsys.integration.data import CHEAP_COLUMNS, Data, load_config
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import group_sizes


def run(block: str = "full") -> None:
    blocks = {
        "full": FEATURES,
        "user_only": [FEATURES[0], FEATURES[2]],
        "anchor_only": [FEATURES[1], FEATURES[3]],
    }
    if block not in blocks:
        raise ValueError(f"Unknown feature block: {block}")
    cfg = config()
    root = Path(cfg["output_dir"])
    directory = root / "model" if block == "full" else root / "models" / block
    directory.mkdir(exist_ok=True, parents=True)
    if (directory / "result.json").exists():
        return
    data = Data(load_config())
    base = data.root / "models" / cfg["baseline_model"]
    reference = json.loads((base / "model.json").read_text(encoding="utf-8"))
    comparison = json.loads(
        Path("artifacts/error-analysis-v1/models/geography/model.json").read_text(encoding="utf-8")
    )
    if data.cfg["train_days"] != cfg["train_days"]:
        raise ValueError("Training dates changed")
    for day in cfg["train_days"] + cfg["validation_days"]:
        if not (root / str(day) / "features.complete.json").exists():
            raise FileNotFoundError(f"Factor features missing for day {day}")
    files = [
        Path("configs/experiments/full_als.toml"),
        *Path("src/recsys/als_features").glob("*.py"),
    ]
    manifest_path = (
        root / "source_manifest.json" if block == "full" else directory / "source_manifest.json"
    )
    write_json(
        manifest_path,
        {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    columns = [*reference["columns"], *blocks[block]]
    parts = []
    for day in cfg["train_days"]:
        targets = pl.read_parquet(data.raw.legacy / str(day) / "targets.parquet")
        frame = (
            data.pool(day, "als", True, 300)
            .select(*KEYS, pl.col("score").alias("retrieval_score"), *CHEAP_COLUMNS[1:])
            .join(targets.with_columns(pl.lit(1).alias("label")), on=KEYS, how="left")
            .with_columns(pl.col("label").fill_null(0))
        )
        frame = frame.join(targets.select("request_id").unique(), on="request_id", how="semi")
        sampled = sample_negatives(frame, data.cfg["negative_count"], cfg["seed"], hard=False)
        lookup = pl.read_parquet(data.root / str(day) / "lookup_als.parquet").select(
            *KEYS, *FEATURE_SETS["no_week"]
        )
        extra = pl.read_parquet(root / str(day) / "features.parquet").select(*KEYS, *blocks[block])
        expected = sampled.height
        sampled = sampled.join(lookup, on=KEYS, validate="1:1").join(extra, on=KEYS, validate="1:1")
        if sampled.height != expected:
            raise ValueError("Missing sampled features")
        parts.append(sampled.select(*KEYS, "label", *columns))
        del frame, sampled, targets, extra, lookup
    train = pl.concat(parts).sort("request_id", "item_id")
    del parts
    signature = hashlib.sha256(
        train.select(*KEYS, "label").hash_rows(seed=42).to_numpy().tobytes()
    ).hexdigest()
    if signature != comparison["training_row_signature"]:
        raise ValueError("Training rows differ from previous controlled ablation")
    if (
        train.height != reference["train_rows"]
        or int(train["label"].sum()) != reference["positive_rows"]
    ):
        raise ValueError("Training population changed")
    if train.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("Missing training values")
    parameters = reference["parameters"]
    values = lightgbm_values(train, columns, reference["categories"])
    model = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=10, **parameters)
    with measure(root, "fit_model", model=f"full_als_{block}") as cost:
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
        "positive_rows": int(train["label"].sum()),
        "training_row_signature": signature,
        "cost": cost,
        "base_model": cfg["baseline_model"],
        "feature_block": block,
    }
    del train, values
    metrics_parts, uppers, daily = [], [], []
    slices = []
    target_context = pl.read_parquet("artifacts/error-analysis-v1/target_errors.parquet")
    for day in cfg["validation_days"]:
        frame = data.frame(day, reference["spec"])
        expected = frame.height
        frame = frame.join(
            pl.read_parquet(root / str(day) / "features.parquet").select(*KEYS, *blocks[block]),
            on=KEYS,
            validate="1:1",
        )
        if frame.height != expected or frame.select(KEYS).is_duplicated().any():
            raise ValueError("Validation candidates changed")
        scores = model.booster_.predict(
            lightgbm_values(frame, columns, reference["categories"]),
            num_threads=parameters["n_jobs"],
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid model scores")
        ranked = rank_predictions(frame, scores)
        q = pl.read_parquet(data.raw.prepared / str(day) / "queries.parquet")
        t = pl.read_parquet(data.raw.prepared / str(day) / "targets.parquet")
        metrics = query_metrics(q, t, ranked)
        if metrics["relevant_items"].sum() != t.height:
            raise ValueError("Target denominator changed")
        top10 = ranked.filter(pl.col("rank") <= 10)
        top10.write_parquet(directory / f"{day}_top10.parquet")
        metrics.write_parquet(directory / f"{day}_metrics.parquet")
        metrics_parts.append(metrics)
        uppers.append(coverage(t, data.pool(day, "als", True, 300), 300))
        daily.append({"day": day, **summarize_metrics(metrics)})
        context = target_context.filter(pl.col("day") == day).select(
            *KEYS, "target_type", "cohort", "model_rank"
        )
        rows = context.join(
            top10.select(*KEYS, pl.col("rank").alias("new_rank")), on=KEYS, how="left"
        )
        slices.extend(
            rows.group_by(group)
            .agg(
                pl.len().alias("targets"),
                (pl.col("model_rank") <= 10).fill_null(False).sum().alias("baseline_top10"),
                pl.col("new_rank").is_not_null().sum().alias("new_top10"),
            )
            .rename({group: "slice"})
            .with_columns(pl.lit(group).alias("dimension"), pl.lit(day).alias("day"))
            for group in ["target_type", "cohort"]
        )
    metrics = pl.concat(metrics_parts)
    metrics.write_parquet(directory / "validation_metrics.parquet")
    pl.DataFrame(daily).write_csv(directory / "daily.csv")
    slices_path = root / "target_slices.csv" if block == "full" else directory / "target_slices.csv"
    pl.concat(slices, how="diagonal_relaxed").write_csv(slices_path)
    baseline = pl.read_parquet(base / "validation_metrics.parquet")
    interval = paired_interval(
        baseline.filter(pl.col("relevant_items") > 0),
        metrics.filter(pl.col("relevant_items") > 0),
        cfg["seed"],
    )
    upper = pl.concat(uppers)
    result = {
        "name": "full_similarities" if block == "full" else f"full_als_{block}",
        **summarize_metrics(metrics),
        **interval,
        "candidate_recall": upper["candidate_recall"].mean(),
        "oracle": upper["oracle_ndcg_10"].mean(),
        "fit_seconds": cost["seconds"],
    }
    previous = json.loads((base / "result.json").read_text(encoding="utf-8"))
    for key in ["candidate_recall", "oracle"]:
        if abs(previous[key] - result[key]) > 1e-12:
            raise ValueError("Fixed-pool coverage changed")
    tracking = MlflowClient(tracking_uri=data.raw.config.tracking_uri)
    experiment = tracking.get_experiment_by_name(cfg["name"])
    eid = experiment.experiment_id if experiment else tracking.create_experiment(cfg["name"])
    tracked = tracking.create_run(eid, tags={"mlflow.runName": result["name"]})
    info["run_id"] = tracked.info.run_id
    write_json(directory / "model.json", info)
    tracking.log_dict(tracked.info.run_id, info, "model.json")
    tracking.log_dict(tracked.info.run_id, cfg, "config.json")
    tracking.log_artifact(tracked.info.run_id, str(directory / "model.txt"))
    tracking.log_artifact(tracked.info.run_id, str(manifest_path))
    for key in ["ndcg_10_positive", "candidate_recall", "oracle", "delta_ndcg_10"]:
        tracking.log_metric(tracked.info.run_id, key, result[key])
    tracking.set_terminated(tracked.info.run_id)
    write_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=["full", "user_only", "anchor_only"], default="full")
    run(parser.parse_args().block)
