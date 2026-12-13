from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMRanker
from mlflow import MlflowClient

from recsys.baseline import paired_interval, rank_predictions
from recsys.benchmarks.training import lightgbm_values
from recsys.expanded.config import write_json
from recsys.expanded.resources import measure
from recsys.metrics import query_metrics, summarize_metrics
from recsys.multiday.rerank_data import EXTRA, config, frame
from recsys.reranking.data import group_sizes

CASES = {
    "rolling_baseline": ("rolling", "reference", False),
    "rolling_control": ("rolling", "reference", True),
    "rolling_updated": ("rolling", "updated", True),
    "validation_baseline": ("validation", "reference", False),
    "validation_control": ("validation", "reference", True),
    "validation_updated": ("validation", "updated", True),
}


def category_mappings(data: pl.DataFrame, names: list[str]) -> dict[str, dict[str, int]]:
    return {
        name: {value: index for index, value in enumerate(sorted(data[name].unique().to_list()))}
        for name in names
    }


def get_frame(day: int, policy: str, extras: bool, sampled: bool) -> pl.DataFrame:
    result = frame(day, policy, sampled=sampled)
    if not extras:
        original = pl.read_parquet(
            Path("artifacts/integration-v1") / str(day) / "pool_als_1.parquet",
            columns=["request_id", "item_id", "score"],
        )
        result = (
            result.join(original, on=["request_id", "item_id"], validate="1:1")
            .with_columns(pl.col("score").alias("retrieval_score"))
            .drop("score")
        )
    return result


def run(name: str) -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    directory = root / "models" / name
    directory.mkdir(exist_ok=True, parents=True)
    if (directory / "result.json").exists():
        return
    split, policy, extras = CASES[name]
    train_days = cfg["rolling_train_days"] if split == "rolling" else cfg["train_days"]
    val_days = cfg["rolling_validation_days"] if split == "rolling" else cfg["validation_days"]
    if max(train_days) + 1 > min(val_days):
        raise ValueError("Future training labels overlap evaluation")
    reference = json.loads((Path(cfg["reference_dir"]) / "model.json").read_text(encoding="utf-8"))
    columns = [*reference["columns"], *(EXTRA if extras else [])]
    parts = [
        get_frame(day, policy, extras, True).select("request_id", "item_id", "label", *columns)
        for day in train_days
    ]
    train = pl.concat(parts).sort("request_id", "item_id")
    del parts
    signature = hashlib.sha256(
        train.select("request_id", "item_id", "label").hash_rows(seed=42).to_numpy().tobytes()
    ).hexdigest()
    if (
        name in ["validation_baseline", "validation_control"]
        and signature != reference["training_row_signature"]
    ):
        raise ValueError("Control training rows differ from full-ALS reference")
    categories = (
        category_mappings(train, list(reference["categories"]))
        if split == "rolling"
        else reference["categories"]
    )
    values = lightgbm_values(train, columns, categories)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite training features")
    model = LGBMRanker(
        objective="lambdarank", lambdarank_truncation_level=10, **reference["parameters"]
    )
    with measure(root, "fit_model", name=name) as cost:
        model.fit(
            values,
            train["label"].to_numpy(),
            group=group_sizes(train),
            feature_name=columns,
            categorical_feature=[columns.index(c) for c in categories],
        )
    info = {
        "columns": columns,
        "categories": categories,
        "parameters": reference["parameters"],
        "train_days": train_days,
        "validation_days": val_days,
        "train_rows": train.height,
        "positive_rows": int(train["label"].sum()),
        "training_row_signature": signature,
        "cost": cost,
        "policy": policy,
        "extras": extras,
        "split": split,
        "training_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    model.booster_.save_model(str(directory / "model.txt"))
    del train, values
    pieces = []
    daily = []
    for day in val_days:
        data = get_frame(day, policy, extras, False)
        predictions = model.booster_.predict(
            lightgbm_values(data, columns, categories),
            num_threads=reference["parameters"]["n_jobs"],
        )
        if not np.isfinite(predictions).all():
            raise ValueError("Invalid prediction")
        ranked = rank_predictions(data, predictions)
        q = pl.read_parquet(Path("artifacts/temporal-full-v2") / str(day) / "queries.parquet")
        t = pl.read_parquet(Path("artifacts/temporal-full-v2") / str(day) / "targets.parquet")
        metrics = query_metrics(q, t, ranked)
        if metrics["relevant_items"].sum() != t.height:
            raise ValueError("Evaluation target denominator changed")
        metrics.write_parquet(directory / f"{day}_metrics.parquet")
        ranked.filter(pl.col("rank") <= 10).write_parquet(directory / f"{day}_top10.parquet")
        pieces.append(metrics)
        daily.append({"day": day, **summarize_metrics(metrics)})
    metrics = pl.concat(pieces)
    metrics.write_parquet(directory / "validation_metrics.parquet")
    pl.DataFrame(daily).write_csv(directory / "daily.csv")
    if name.endswith("_baseline"):
        interval = {"delta_ndcg_10": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    else:
        base = root / "models" / f"{split}_baseline"
        baseline = pl.read_parquet(base / "validation_metrics.parquet")
        interval = paired_interval(
            baseline.filter(pl.col("relevant_items") > 0),
            metrics.filter(pl.col("relevant_items") > 0),
            cfg["seed"],
        )
    result = {
        "name": name,
        "split": split,
        **summarize_metrics(metrics),
        **interval,
        "fit_seconds": cost["seconds"],
    }
    tracking = MlflowClient(tracking_uri="sqlite:///artifacts/baseline-v1/mlflow.db")
    experiment = tracking.get_experiment_by_name(cfg["name"])
    eid = experiment.experiment_id if experiment else tracking.create_experiment(cfg["name"])
    tracked = tracking.create_run(eid, tags={"mlflow.runName": name})
    info["run_id"] = tracked.info.run_id
    write_json(directory / "model.json", info)
    tracking.log_dict(tracked.info.run_id, info, "model.json")
    tracking.log_artifact(tracked.info.run_id, str(directory / "model.txt"))
    tracking.log_artifact(tracked.info.run_id, str(root / "contract.json"))
    for key in ["ndcg_10_positive", "delta_ndcg_10", "ci_low", "ci_high"]:
        tracking.log_metric(tracked.info.run_id, key, result[key])
    tracking.set_terminated(tracked.info.run_id)
    write_json(directory / "result.json", result)
    print(json.dumps(result), flush=True)
