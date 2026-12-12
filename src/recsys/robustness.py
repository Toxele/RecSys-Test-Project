"""Frozen temporal comparisons using cached Top-300 inputs and ALS features."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tomllib
from pathlib import Path
from time import perf_counter

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import polars as pl
from lightgbm import LGBMRanker

from recsys.baseline import paired_interval, rank_predictions
from recsys.benchmarks.training import lightgbm_values
from recsys.expanded.config import write_json
from recsys.metrics import query_metrics, summarize_metrics
from recsys.multiday.rerank_train import category_mappings, get_frame
from recsys.reranking.data import group_sizes

KEYS = ["request_id", "item_id"]
CONFIG = Path("configs/experiments/robustness.toml")


def validate_folds(folds: list[dict]) -> None:
    names = [fold["name"] for fold in folds]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate fold name")
    evaluation = []
    for fold in folds:
        train, test = fold["train_days"], fold["evaluation_days"]
        if not train or not test or max(train) + 1 > min(test):
            raise ValueError("Training labels must mature before evaluation")
        if len(set(train)) != len(train) or len(set(test)) != len(test):
            raise ValueError("Duplicate cutoff")
        evaluation.extend(test)
    if len(set(evaluation)) != len(evaluation):
        raise ValueError("Evaluation periods overlap")


def small_training(frame: pl.DataFrame, positive_groups: int, seed: int) -> pl.DataFrame:
    """Keep a deterministic prefix, including zero-hit groups within that prefix."""
    groups = (
        frame.group_by("request_id")
        .agg(pl.col("label").max().alias("positive"))
        .with_columns(pl.col("request_id").hash(seed=seed).alias("order"))
        .sort("order", "request_id")
        .with_columns(pl.col("positive").cum_sum().alias("positives_so_far"))
    )
    if int(groups["positive"].sum()) < positive_groups:
        raise ValueError("Not enough positive groups for size comparison")
    stop = groups.filter(pl.col("positives_so_far") == positive_groups).head(1)["order"][0]
    selected = groups.filter(pl.col("order") <= stop).select("request_id")
    return frame.join(selected, on="request_id", how="semi").sort(KEYS)


def source_files(day: int) -> list[Path]:
    multi = Path("artifacts/multiday-rerank-v1")
    return [
        multi / str(day) / "reference_pool.parquet",
        multi / str(day) / "behavior.parquet",
        multi / str(day) / "multiday_features.parquet",
        multi / "factors" / str(day) / "features.parquet",
        Path("artifacts/integration-v1") / str(day) / "pool_als_1.parquet",
        Path("artifacts/research-v1") / str(day) / "targets.parquet",
        Path("artifacts/temporal-full-v2") / str(day) / "queries.parquet",
        Path("artifacts/temporal-full-v2") / str(day) / "targets.parquet",
    ]


def contract(cfg: dict) -> dict:
    days = sorted({d for f in cfg["folds"] for d in f["train_days"] + f["evaluation_days"]})
    files = [
        CONFIG,
        Path(__file__),
        Path("uv.lock"),
        Path("src/recsys/metrics.py"),
        Path("src/recsys/multiday/rerank_data.py"),
        Path("src/recsys/multiday/rerank_train.py"),
        Path("src/recsys/benchmarks/training.py"),
        Path(cfg["reference_model"]) / "model.json",
        Path(cfg["candidate_model"]) / "model.json",
    ]
    return {
        "config": cfg,
        "code_and_models": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "inputs": {
            str(p): [p.stat().st_size, p.stat().st_mtime_ns]
            for day in days
            for p in source_files(day)
        },
        "primary": "query mean NDCG@10 over queries with at least one eligible target",
        "uncertainty": "paired bootstrap of users, preserving their query contributions",
        "selection": "fixed model parameters, no fold tuning or early stopping",
        "availability": "all eligible targets retained, historical availability unknown",
    }


def cached_frame(root: Path, day: int, columns: list[str], *, sampled: bool) -> pl.DataFrame:
    path = root / "inputs" / f"{day}_{'train' if sampled else 'evaluation'}.parquet"
    if not path.exists():
        print(f"Read cached source features day={day} sampled={sampled}", flush=True)
        data = get_frame(day, "reference", False, sampled).select(*KEYS, "label", *columns)
        if data.select(KEYS).is_duplicated().any():
            raise ValueError("Duplicate query-item keys")
        path.parent.mkdir(exist_ok=True, parents=True)
        temporary = path.with_suffix(".tmp.parquet")
        data.write_parquet(temporary)
        temporary.replace(path)
    return pl.read_parquet(path)


def fit_and_score(cfg: dict, fold: dict, name: str, *, small: bool = False) -> dict:
    root = Path(cfg["output_dir"])
    directory = root / fold["name"] / (name + ("_10k" if small else ""))
    directory.mkdir(exist_ok=True, parents=True)
    result_path = directory / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    candidate = json.loads((Path(cfg["candidate_model"]) / "model.json").read_text())
    reference = json.loads((Path(cfg[f"{name}_model"]) / "model.json").read_text())
    columns = reference["columns"]
    train = pl.concat(
        [cached_frame(root, d, candidate["columns"], sampled=True) for d in fold["train_days"]]
    ).sort(KEYS)
    if small:
        train = small_training(train, cfg["small_positive_groups"], cfg["seed"])
    categories = category_mappings(train, list(reference["categories"]))
    values = lightgbm_values(train, columns, categories)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite training features")
    parameters = reference["parameters"]
    if parameters != candidate["parameters"]:
        raise ValueError("Model hyperparameters differ between arms")
    model = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=10, **parameters)
    start = perf_counter()
    model.fit(
        values,
        train["label"].to_numpy(),
        group=group_sizes(train),
        feature_name=columns,
        categorical_feature=[columns.index(c) for c in categories],
    )
    info = {
        "fold": fold["name"],
        "name": name + ("_10k" if small else ""),
        "train_rows": train.height,
        "train_groups": train["request_id"].n_unique(),
        "positive_groups": train.filter(pl.col("label") > 0)["request_id"].n_unique(),
        "training_row_signature": hashlib.sha256(
            train.select(*KEYS, "label").hash_rows(seed=42).to_numpy().tobytes()
        ).hexdigest(),
        "fit_seconds": perf_counter() - start,
        "parameters": parameters,
        "columns": columns,
        "categories": categories,
    }
    if fold["name"] == "late" and not small:
        expected = candidate["training_row_signature"]
        if info["training_row_signature"] != expected:
            raise ValueError("Late-fold training rows differ from the frozen comparison")
    model.booster_.save_model(str(directory / "model.txt"))
    write_json(directory / "model.json", info)
    del train, values
    pieces, daily = [], []
    for day in fold["evaluation_days"]:
        data = cached_frame(root, day, candidate["columns"], sampled=False)
        scores = model.booster_.predict(
            lightgbm_values(data, columns, categories), num_threads=parameters["n_jobs"]
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid predictions")
        ranked = rank_predictions(data, scores)
        temporal = Path("artifacts/temporal-full-v2") / str(day)
        queries = pl.read_parquet(temporal / "queries.parquet")
        targets = pl.read_parquet(temporal / "targets.parquet")
        metrics = query_metrics(queries, targets, ranked)
        if metrics["relevant_items"].sum() != targets.height:
            raise ValueError("Target denominator changed")
        metrics = metrics.with_columns(pl.lit(day).alias("day"))
        metrics.write_parquet(directory / f"{day}_metrics.parquet")
        ranked.filter(pl.col("rank") <= 10).write_parquet(directory / f"{day}_top10.parquet")
        pieces.append(metrics)
        daily.append({"day": day, **summarize_metrics(metrics)})
        print(f"Scored {fold['name']} {info['name']} day={day}", flush=True)
        del data, scores, ranked
    pl.concat(pieces).write_parquet(directory / "metrics.parquet")
    result = {**info, "daily": daily, **summarize_metrics(pl.concat(pieces))}
    write_json(result_path, result)
    return result


def summarize(cfg: dict) -> None:
    root = Path(cfg["output_dir"])
    rows, base_parts, new_parts = [], [], []
    for fold in cfg["folds"]:
        paths = [
            root / fold["name"] / name / "metrics.parquet" for name in ["reference", "candidate"]
        ]
        if not all(p.exists() and p.with_name("result.json").exists() for p in paths):
            continue
        base, new = [pl.read_parquet(p).filter(pl.col("relevant_items") > 0) for p in paths]
        rows.append(
            {
                "fold": fold["name"],
                "positive_queries": base.height,
                "users": base["user_id"].n_unique(),
                "reference": base["ndcg_10"].mean(),
                "candidate": new["ndcg_10"].mean(),
                **paired_interval(base, new, cfg["seed"]),
            }
        )
        base_parts.append(base)
        new_parts.append(new)
    if rows:
        pl.DataFrame(rows).write_csv(root / "fold_comparison.csv")
        write_json(
            root / "pooled_comparison.json",
            paired_interval(pl.concat(base_parts), pl.concat(new_parts), cfg["seed"]),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+")
    parser.add_argument("--skip-size-check", action="store_true")
    args = parser.parse_args()
    cfg = tomllib.loads(CONFIG.read_text())
    validate_folds(cfg["folds"])
    root = Path(cfg["output_dir"])
    registered = contract(cfg)
    path = root / "contract.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != registered:
        raise ValueError("Robustness inputs changed. Use a new output directory.")
    write_json(path, registered)
    names = args.folds or [fold["name"] for fold in cfg["folds"]]
    if set(names) - {fold["name"] for fold in cfg["folds"]}:
        raise ValueError("Unknown fold")
    for fold in cfg["folds"]:
        if fold["name"] not in names:
            continue
        for name in ["reference", "candidate"]:
            write_json(
                root / "progress.json", {"state": "running", "fold": fold["name"], "model": name}
            )
            fit_and_score(cfg, fold, name)
            summarize(cfg)
        if fold["name"] == "late" and not args.skip_size_check:
            fit_and_score(cfg, fold, "candidate", small=True)
    write_json(root / "progress.json", {"state": "completed", "folds": names})


if __name__ == "__main__":
    main()
