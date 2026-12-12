from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import polars as pl
from mlflow import MlflowClient
from mlflow.entities import Param

from recsys.baseline_data import CAT_FEATURES, FEATURE_SETS, BaselineConfig, prepare_all
from recsys.metrics import query_metrics, summarize_metrics


def rank_predictions(frame: pl.DataFrame, scores: object) -> pl.DataFrame:
    return (
        frame.select("request_id", "item_id")
        .with_columns(pl.Series("score", scores))
        .sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank"))
    )


def paired_interval(a: pl.DataFrame, b: pl.DataFrame, seed: int) -> dict[str, float]:
    import numpy as np

    pairs = a.select("request_id", "user_id", pl.col("ndcg_10").alias("base")).join(
        b.select("request_id", pl.col("ndcg_10").alias("new")), on="request_id", how="inner"
    )
    if pairs.height != a.height or pairs.height != b.height:
        raise ValueError("Paired comparison requires identical queries")
    # Resample users, retaining their total query contribution.
    groups = (
        pairs.with_columns((pl.col("new") - pl.col("base")).alias("delta"))
        .group_by("user_id")
        .agg(pl.col("delta").sum().alias("delta_sum"), pl.len().alias("queries"))
        .sort("user_id")
    )
    sums, counts = groups["delta_sum"].to_numpy(), groups["queries"].to_numpy()
    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(1000):
        indices = generator.integers(0, groups.height, groups.height)
        draws.append(sums[indices].sum() / counts[indices].sum())
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "delta_ndcg_10": float((pairs["new"] - pairs["base"]).mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def run(config: BaselineConfig, variants: list[str], models: list[str]) -> None:
    import numpy as np
    from catboost import CatBoostClassifier, CatBoostRanker, Pool

    output = Path(config.output_dir)
    verify_run_contract(config)
    prepared = prepare_all(config)
    verify_run_contract(config, prepared_key=prepared[0][2].parent.name)
    split_data = {}
    provenance = []
    for split in ("train", "validation", "test"):
        directories = [(day, path) for day, role, path in prepared if role == split]
        split_data[split] = tuple(
            pl.concat([pl.read_parquet(path / f"{name}.parquet") for _, path in directories])
            for name in ("queries", "targets", "features")
        )
        provenance.extend(
            {"day": day, "split": split, **json.loads((path / "complete.json").read_text())}
            for day, path in directories
        )
    pl.DataFrame(provenance).write_csv(output / "prepared_summary.csv")
    concentration_report(prepared).write_csv(output / "target_concentration.csv")
    source_paths = [
        Path(__file__),
        Path(__file__).with_name("baseline_data.py"),
        Path(__file__).with_name("metrics.py"),
    ]
    source_hash = hashlib.sha256(b"".join(path.read_bytes() for path in source_paths)).hexdigest()
    source_directory = output / "source" / source_hash
    source_directory.mkdir(parents=True, exist_ok=True)
    for path in [*source_paths, Path("uv.lock"), Path("pyproject.toml")]:
        (source_directory / path.name).write_bytes(path.read_bytes())
    client = MlflowClient(tracking_uri=config.tracking_uri)
    experiment = client.get_experiment_by_name(config.name)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(config.name)
    )
    records = []
    for split in ("validation", "test"):
        queries, targets, frame = split_data[split]
        metrics = query_metrics(queries, targets, rank_predictions(frame, frame["retrieval_score"]))
        metrics.write_parquet(output / f"retrieval_{split}_queries.parquet")
        records.append(
            {
                "model": "retrieval",
                "features": "fixed",
                "split": split,
                **summarize_metrics(metrics),
                "fit_seconds": 0.0,
                "predict_seconds": 0.0,
            }
        )
        oracle = query_metrics(
            queries,
            targets,
            rank_predictions(frame, frame["label"] * 1_000_000 + frame["retrieval_score"]),
        )
        records.append(
            {
                "model": "oracle",
                "features": "fixed",
                "split": split,
                **summarize_metrics(oracle),
                "fit_seconds": 0.0,
                "predict_seconds": 0.0,
            }
        )
    for variant in variants:
        columns = FEATURE_SETS[variant]
        for kind in models:
            directory = output / f"{kind}_{variant}"
            marker = directory / "complete.json"
            if marker.exists():
                saved = json.loads(marker.read_text(encoding="utf-8"))
                if saved["source_hash"] != source_hash:
                    raise ValueError(
                        "Completed model belongs to another code version. Use a new output_dir."
                    )
                if all(
                    (directory / f"{role}_queries.parquet").exists()
                    for role in ["validation", "test"]
                ):
                    records.extend(saved["records"])
                    continue
            print(f"Training {kind}, features={variant}", flush=True)
            started = perf_counter()
            train = split_data["train"][2]
            if kind == "ranker":
                train = train.filter(pl.col("label").sum().over("request_id") > 0)
            train = train.sort("request_id", "item_id")
            categories = [column for column in CAT_FEATURES if column in columns]
            pool = Pool(
                train.select(columns).to_numpy(),
                label=train["label"].to_numpy(),
                cat_features=categories,
                feature_names=columns,
                group_id=train["request_id"].to_numpy() if kind == "ranker" else None,
            )
            parameters = {
                "iterations": config.iterations,
                "depth": config.depth,
                "learning_rate": config.learning_rate,
                "random_seed": config.seed,
                "thread_count": config.threads,
                "verbose": False,
                "allow_writing_files": False,
            }
            model = (
                CatBoostRanker(loss_function="YetiRank:mode=NDCG;top=10", **parameters)
                if kind == "ranker"
                else CatBoostClassifier(loss_function="Logloss", **parameters)
            )
            model.fit(pool)
            fit_seconds = perf_counter() - started
            directory = output / f"{kind}_{variant}"
            directory.mkdir(exist_ok=True)
            model.save_model(str(directory / "model.cbm"))
            importance = model.get_feature_importance(pool, type="PredictionValuesChange")
            pl.DataFrame({"feature": columns, "importance": importance}).sort(
                "importance", descending=True
            ).write_csv(directory / "feature_importance.csv")
            run = client.create_run(
                experiment_id,
                tags={"mlflow.runName": f"{kind}-{variant}", "code_sha256": source_hash},
            )
            run_id = run.info.run_id
            model_records = []
            try:
                client.log_dict(run_id, asdict(config), "config.json")
                client.log_batch(
                    run_id,
                    params=[
                        Param(name, str(value))
                        for name, value in {
                            "model": kind,
                            "feature_set": variant,
                            "iterations": config.iterations,
                            "depth": config.depth,
                            "learning_rate": config.learning_rate,
                            "seed": config.seed,
                            "sample_modulo": config.sample_modulo,
                            "candidate_budget": config.candidate_budget,
                        }.items()
                    ],
                )
                client.log_dict(
                    run_id,
                    {
                        "python": sys.version,
                        **{
                            name: version(name)
                            for name in ("catboost", "numpy", "polars", "mlflow")
                        },
                    },
                    "runtime.json",
                )
                client.log_artifacts(run_id, str(source_directory), artifact_path="source")
                client.log_dict(
                    run_id, {"columns": columns, "cat_features": categories}, "features.json"
                )
                client.log_artifact(run_id, str(output / "dataset.json"))
                client.log_artifact(run_id, str(output / "prepared_summary.csv"))
                client.log_artifact(run_id, str(directory / "model.cbm"))
                client.log_artifact(run_id, str(directory / "feature_importance.csv"))
                for split in ("validation", "test"):
                    queries, targets, frame = split_data[split]
                    before_prediction = perf_counter()
                    evaluation_pool = Pool(
                        frame.select(columns).to_numpy(),
                        cat_features=categories,
                        feature_names=columns,
                    )
                    scores = (
                        model.predict(evaluation_pool)
                        if kind == "ranker"
                        else model.predict(evaluation_pool, prediction_type="RawFormulaVal")
                    )
                    prediction_seconds = perf_counter() - before_prediction
                    metrics = query_metrics(queries, targets, rank_predictions(frame, scores))
                    metrics.write_parquet(directory / f"{split}_queries.parquet")
                    values = summarize_metrics(metrics)
                    for name, value in values.items():
                        client.log_metric(run_id, f"{split}_{name}", value)
                    record = {
                        "model": kind,
                        "features": variant,
                        "split": split,
                        **values,
                        "fit_seconds": fit_seconds,
                        "predict_seconds": prediction_seconds,
                        "run_id": run_id,
                    }
                    records.append(record)
                    model_records.append(record)
                    print(json.dumps(record), flush=True)
                    daily_records = []
                    for day in (
                        config.validation_days if split == "validation" else config.test_days
                    ):
                        subset_ids = (
                            frame.filter(pl.col("cutoff_day") == day).select("request_id").unique()
                        )
                        subset = metrics.join(subset_ids, on="request_id", how="semi")
                        daily_records.append({"day": day, **summarize_metrics(subset)})
                    pl.DataFrame(daily_records).write_csv(directory / f"{split}_daily.csv")
                    client.log_artifact(run_id, str(directory / f"{split}_daily.csv"))
                    client.log_artifact(run_id, str(directory / f"{split}_queries.parquet"))
                client.set_terminated(run_id, status="FINISHED")
                marker.write_text(
                    json.dumps({"source_hash": source_hash, "records": model_records}, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                client.set_terminated(run_id, status="FAILED")
                raise
            del pool, model, evaluation_pool
            np.random.seed(config.seed)
    result_path = output / "comparison.csv"
    current = pl.DataFrame(records)
    if result_path.exists():
        previous = pl.read_csv(result_path).join(
            current.select("model", "features", "split"),
            on=["model", "features", "split"],
            how="anti",
        )
        current = pl.concat([previous, current], how="diagonal_relaxed")
    current.sort("split", "model", "features").write_csv(result_path)
    comparisons = []
    for kind in models:
        for variant in ("eda", "intent", "no_week"):
            a, b = (
                output / f"{kind}_base/test_queries.parquet",
                output / f"{kind}_{variant}/test_queries.parquet",
            )
            if a.exists() and b.exists():
                comparisons.append(
                    {
                        "model": kind,
                        "features": variant,
                        **paired_interval(
                            pl.read_parquet(a).filter(pl.col("relevant_items") > 0),
                            pl.read_parquet(b).filter(pl.col("relevant_items") > 0),
                            config.seed,
                        ),
                    }
                )
        without_week = output / f"{kind}_no_week/test_queries.parquet"
        with_week = output / f"{kind}_eda/test_queries.parquet"
        if without_week.exists() and with_week.exists():
            comparisons.append(
                {
                    "model": kind,
                    "features": "week_addition",
                    **paired_interval(
                        pl.read_parquet(without_week).filter(pl.col("relevant_items") > 0),
                        pl.read_parquet(with_week).filter(pl.col("relevant_items") > 0),
                        config.seed,
                    ),
                }
            )
    if comparisons:
        pl.DataFrame(comparisons).write_csv(output / "paired_comparison.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fixed-candidate recommendation baselines")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/baseline.toml"))
    parser.add_argument(
        "--variants", nargs="+", choices=list(FEATURE_SETS), default=["base", "eda"]
    )
    parser.add_argument(
        "--models", nargs="+", choices=["classifier", "ranker"], default=["classifier", "ranker"]
    )
    args = parser.parse_args()
    run(BaselineConfig.load(args.config), args.variants, args.models)


def concentration_report(prepared: list[tuple[int, str, Path]]) -> pl.DataFrame:
    rows = []
    for day, _, path in prepared:
        queries = pl.read_parquet(path / "queries.parquet")
        targets = pl.read_parquet(path / "targets.parquet").join(queries, on="request_id")
        groups = (
            targets.group_by("user_id")
            .agg(
                pl.len().alias("target_pairs"),
                pl.col("request_id").n_unique().alias("positive_queries"),
            )
            .sort("target_pairs", descending=True)
        )
        rows.append(
            {
                "day": day,
                "targets": targets.height,
                "positive_queries": targets["request_id"].n_unique(),
                "users_with_targets": groups.height,
                "largest_user_target_pairs": groups["target_pairs"][0] if groups.height else 0,
                "largest_user_positive_queries": groups["positive_queries"][0]
                if groups.height
                else 0,
                "unique_user_targets": targets.unique(subset=["user_id", "item_id"]).height,
            }
        )
    return pl.DataFrame(rows)


def verify_run_contract(config: BaselineConfig, *, prepared_key: str | None = None) -> None:
    directory = Path(config.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "experiment.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if previous.get("config", asdict(config)) != asdict(config):
        raise ValueError(
            "Output directory belongs to another configuration. Choose a new output_dir."
        )
    if prepared_key and previous.get("prepared_key", prepared_key) != prepared_key:
        raise ValueError(
            "Prepared data changed. Choose a new output_dir for a separate comparison."
        )
    if prepared_key:
        path.write_text(
            json.dumps({"config": asdict(config), "prepared_key": prepared_key}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
