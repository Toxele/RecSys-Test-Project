from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import Booster, LGBMClassifier, LGBMRanker
from mlflow import MlflowClient
from mlflow.entities import Param

from recsys.baseline import paired_interval, rank_predictions
from recsys.baseline_data import CAT_FEATURES
from recsys.benchmarks.training import lightgbm_values, sample_negatives
from recsys.expanded.config import write_json
from recsys.expanded.pools import coverage
from recsys.expanded.resources import measure
from recsys.integration.data import CHEAP_COLUMNS, COLUMNS, KEYS, SOURCES, Data
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import group_sizes


def fit(data: Data, spec: dict) -> tuple[Booster, dict]:
    root = data.root / "models" / spec["name"]
    if (root / "model.json").exists():
        info = json.loads((root / "model.json").read_text(encoding="utf-8"))
        if info["spec"] != spec:
            raise ValueError("Model specification changed")
        return Booster(model_file=str(root / "model.txt")), info
    root.mkdir(parents=True, exist_ok=True)
    selector = spec.get("selector", False)
    columns = CHEAP_COLUMNS if selector else COLUMNS
    cfg = data.cfg
    parts, rows = [], []
    with measure(data.root, "assemble_training", model=spec["name"]):
        for day in spec["days"]:
            frame = data.frame(day, spec, cheap=selector)
            targets = pl.read_parquet(data.raw.legacy / str(day) / "targets.parquet")
            if not selector:
                frame = frame.join(
                    targets.select("request_id").unique(), on="request_id", how="semi"
                )
            counts = frame.group_by("request_id").agg(pl.col("label").sum().alias("positives"))
            sampled = sample_negatives(frame, cfg["negative_count"], cfg["seed"], hard=False)
            parts.append(sampled.select(*KEYS, "label", *columns))
            rows.append(
                {
                    "day": day,
                    "queries": counts.height,
                    "positive_groups": counts.filter(pl.col("positives") > 0).height,
                    "positive_rows": int(frame["label"].sum()),
                    "rows": sampled.height,
                }
            )
        train = pl.concat(parts).sort("request_id", "item_id")
    categories = {
        c: {v: i for i, v in enumerate(sorted(train[c].unique()))}
        for c in columns
        if c in CAT_FEATURES
    }
    parameters = {
        "n_estimators": cfg["selector_iterations"] if selector else cfg["iterations"],
        "num_leaves": 15 if selector else cfg["num_leaves"],
        "learning_rate": cfg["learning_rate"],
        "min_child_samples": 20,
        "reg_lambda": 1.0,
        "random_state": cfg["seed"],
        "n_jobs": cfg["threads"],
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    values = lightgbm_values(train, columns, categories)
    model = (
        LGBMClassifier(objective="binary", **parameters)
        if selector
        else LGBMRanker(objective="lambdarank", lambdarank_truncation_level=10, **parameters)
    )
    options = {
        "feature_name": columns,
        "categorical_feature": [columns.index(c) for c in categories],
    }
    if not selector:
        options["group"] = group_sizes(train)
    with measure(data.root, "fit_model", model=spec["name"]) as cost:
        model.fit(values, train["label"].to_numpy(), **options)
    temporary = root / "model.tmp.txt"
    model.booster_.save_model(str(temporary))
    temporary.replace(root / "model.txt")
    info = {
        "spec": spec,
        "columns": columns,
        "categories": categories,
        "parameters": parameters,
        "training_days": rows,
        "train_queries": train["request_id"].n_unique(),
        "train_rows": train.height,
        "positive_rows": int(train["label"].sum()),
        "cost": cost,
    }
    tracking = MlflowClient(tracking_uri=data.raw.config.tracking_uri)
    experiment = tracking.get_experiment_by_name(cfg["name"])
    eid = experiment.experiment_id if experiment else tracking.create_experiment(cfg["name"])
    run = tracking.create_run(eid, tags={"mlflow.runName": spec["name"]})
    info["run_id"] = run.info.run_id
    tracking.log_dict(run.info.run_id, info, "model.json")
    tracking.log_dict(run.info.run_id, cfg, "config.json")
    tracking.log_batch(
        run.info.run_id,
        params=[
            Param(k, str(v))
            for k, v in {
                **parameters,
                "family": spec["family"],
                "memory": spec["memory"],
                "limit": spec["limit"],
                "selector": selector,
                "negative_count": cfg["negative_count"],
            }.items()
        ],
    )
    tracking.log_artifact(run.info.run_id, str(root / "model.txt"))
    tracking.set_terminated(run.info.run_id)
    write_json(root / "model.json", info)
    print(f"Fitted {spec['name']}, {cost['seconds']:.1f}s, {train.height} rows", flush=True)
    return model.booster_, info


def predict(model: Booster, frame: pl.DataFrame, info: dict, threads: int) -> np.ndarray:
    values = model.predict(
        lightgbm_values(frame, info["columns"], info["categories"]), num_threads=threads
    )
    if not np.isfinite(values).all():
        raise ValueError("Non-finite model prediction")
    return values


def evaluate(data: Data, spec: dict) -> dict:
    root = data.root / "models" / spec["name"]
    if (root / "result.json").exists():
        return json.loads((root / "result.json").read_text(encoding="utf-8"))
    model, info = fit(data, spec)
    metrics_parts, coverage_parts, daily, source_rows = [], [], [], []
    for day in data.cfg["validation_days"]:
        frame = data.frame(day, spec)
        with measure(data.root, "score_validation", model=spec["name"], day=day) as cost:
            scores = predict(model, frame, info, data.cfg["threads"])
            ranked = rank_predictions(frame, scores)
        q = pl.read_parquet(data.raw.prepared / str(day) / "queries.parquet")
        t = pl.read_parquet(data.raw.prepared / str(day) / "targets.parquet")
        metrics = query_metrics(q, t, ranked)
        if metrics["relevant_items"].sum() != t.height:
            raise ValueError("Dropped eligible targets")
        metrics.write_parquet(root / f"{day}_metrics.parquet")
        ranked.write_parquet(root / f"{day}_ranked.parquet")
        metrics_parts.append(metrics)
        if spec.get("cascade"):
            pool = pl.read_parquet(
                data.root / str(day) / f"selected_{spec['family']}_{int(spec['memory'])}.parquet"
            )
        else:
            pool = data.pool(day, spec["family"], spec["memory"], spec["limit"])
        upper = coverage(t, pool, spec["limit"])
        coverage_parts.append(upper)
        sizes = pool.group_by("request_id").len()["len"]
        oracle = {
            f"oracle_after_{k}": coverage(t, ranked, k)["oracle_ndcg_10"].mean() for k in [30, 50]
        }
        daily.append(
            {
                "day": day,
                **summarize_metrics(metrics),
                **oracle,
                "score_seconds": cost["seconds"],
                "candidate_rows": pool.height,
                "scored_queries": pool["request_id"].n_unique(),
                "pool_size_p50": sizes.median(),
                "pool_size_p90": sizes.quantile(0.9),
                "pool_size_max": sizes.max(),
            }
        )
        target_pool = t.join(pool, on=KEYS)
        total_native = pl.sum_horizontal([pl.col(f"source_{s}_native") for s in SOURCES])
        for source in SOURCES:
            flag = pl.col(f"source_{source}_native") > 0
            source_rows.append(
                {
                    "name": spec["name"],
                    "day": day,
                    "source": source,
                    "target_pairs": t.height,
                    "native_hits": target_pool.filter(flag).height,
                    "exclusive_native_hits": target_pool.filter(flag & (total_native == 1)).height,
                }
            )
    metrics = pl.concat(metrics_parts)
    metrics.write_parquet(root / "validation_metrics.parquet")
    pl.DataFrame(daily).write_csv(root / "daily.csv")
    pl.DataFrame(source_rows).write_csv(root / "source_contribution.csv")
    upper = pl.concat(coverage_parts)
    result = {
        "name": spec["name"],
        "family": spec["family"],
        "memory": spec["memory"],
        "limit": spec["limit"],
        "cascade": spec.get("cascade", False),
        **summarize_metrics(metrics),
        "oracle": upper["oracle_ndcg_10"].mean(),
        "candidate_recall": upper["candidate_recall"].mean(),
        "oracle_after_30": sum(r["oracle_after_30"] * r["queries_with_targets"] for r in daily)
        / sum(r["queries_with_targets"] for r in daily),
        "oracle_after_50": sum(r["oracle_after_50"] * r["queries_with_targets"] for r in daily)
        / sum(r["queries_with_targets"] for r in daily),
        "fit_seconds": info["cost"]["seconds"],
        "train_queries": info["train_queries"],
        "train_positive_groups": sum(r["positive_groups"] for r in info["training_days"]),
        "train_positive_rows": sum(r["positive_rows"] for r in info["training_days"]),
        "validation_candidate_rows": sum(r["candidate_rows"] for r in daily),
        "validation_scored_queries": sum(r["scored_queries"] for r in daily),
        "pool_size_max": max(r["pool_size_max"] for r in daily),
    }
    write_json(root / "result.json", result)
    tracking = MlflowClient(tracking_uri=data.raw.config.tracking_uri)
    for key in ["ndcg_10_positive", "candidate_recall", "oracle", "fit_seconds"]:
        tracking.log_metric(info["run_id"], f"validation_{key}", result[key])
    print(json.dumps(result), flush=True)
    return result


def compare(root: Path, a: str, b: str, seed: int) -> dict:
    parts = [
        pl.read_parquet(root / "models" / name / "validation_metrics.parquet").filter(
            pl.col("relevant_items") > 0
        )
        for name in [a, b]
    ]
    return {"reference": a, "name": b, **paired_interval(*parts, seed)}
