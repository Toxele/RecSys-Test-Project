from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, FeaturesData, Pool
from lightgbm import LGBMRanker
from mlflow import MlflowClient
from mlflow.entities import Param

from recsys.baseline import rank_predictions
from recsys.baseline_data import CAT_FEATURES, DAY_US, FEATURE_SETS
from recsys.benchmarks.data import (
    Data,
    ResearchConfig,
    features,
    fixed_candidates,
    freeze,
    pair_stats,
)
from recsys.benchmarks.retrieval import SCHEMA
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import group_sizes, informative


def sample_negatives(frame: pl.DataFrame, count: int, seed: int, *, hard: bool) -> pl.DataFrame:
    positives = frame.filter(pl.col("label") > 0)
    negatives = frame.filter(pl.col("label") == 0)
    selected = negatives.clear()
    if hard:
        selected = (
            negatives.sort(
                ["request_id", "retrieval_score", "item_id"], descending=[False, True, False]
            )
            .group_by("request_id", maintain_order=True)
            .head(count // 2)
        )
        negatives = negatives.join(
            selected.select("request_id", "item_id"), on=["request_id", "item_id"], how="anti"
        )
    random = (
        negatives.with_columns(
            pl.struct("request_id", "item_id").hash(seed=seed).alias("random_order")
        )
        .sort("request_id", "random_order")
        .group_by("request_id", maintain_order=True)
        .head(count - count // 2 if hard else count)
        .drop("random_order")
    )
    return pl.concat([positives, selected, random]).sort("request_id", "item_id")


def cat_pool(frame: pl.DataFrame, columns: list[str], *, grouped: bool) -> Pool:
    categories = [column for column in columns if column in CAT_FEATURES]
    numeric = [column for column in columns if column not in categories]
    category_values = frame.select(categories).to_numpy().astype(object)
    data = FeaturesData(
        num_feature_data=frame.select(pl.col(numeric).cast(pl.Float32)).to_numpy(),
        cat_feature_data=category_values,
        num_feature_names=numeric,
        cat_feature_names=categories,
    )
    return Pool(
        data,
        label=frame["label"].to_numpy(),
        group_id=frame["request_id"].to_numpy() if grouped else None,
    )


def prepare_day(data: Data, day: int, pool_name: str) -> None:
    directory = data.output / str(day)
    directory.mkdir(exist_ok=True)
    feature_path = directory / f"features_{pool_name}.parquet"
    if feature_path.exists():
        return
    queries, targets, _ = data.selected(day)
    events_path = directory / "user_history.parquet"
    if not events_path.exists():
        data.history(day, queries.select("user_id")).write_parquet(events_path)
    events = pl.read_parquet(events_path)
    if events["event_time_offset_us"].max() > day * DAY_US:
        raise ValueError("Future event in ranking features")
    stats = data.item_stats(day)
    prediction_path = directory / f"{pool_name}.parquet"
    if not prediction_path.exists():
        if pool_name != "fixed":
            raise ValueError(f"Missing {pool_name} retrieval for training day={day}")
        contacts = data.first_contacts.filter(pl.col("first_contact_us") <= day * DAY_US).select(
            "user_id", "item_id"
        )
        ranked = fixed_candidates(queries, data.catalog, stats, pair_stats(events), contacts)
        ranked = (
            ranked.select("request_id", "item_id", "rank", "score")
            .with_columns(pl.lit("model").alias("source"))
            .cast(SCHEMA)
        )
        ranked.write_parquet(prediction_path)
        (directory / "fixed.complete.json").write_text(
            json.dumps(
                {
                    "scope": "all target queries plus fixed hash background sample",
                    "cutoff_us": day * DAY_US,
                }
            ),
            encoding="utf-8",
        )
        queries.write_parquet(directory / "scored_queries.parquet")
    else:
        ranked = pl.read_parquet(prediction_path)
    frame = features(ranked, queries, targets, stats, events, data.catalog, day)
    if frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("Null ranking input")
    frame.write_parquet(feature_path)
    print(
        f"Features {pool_name} day={day}: rows={frame.height}, positives={frame['label'].sum()}",
        flush=True,
    )


def train_frame(data: Data, pool_name: str) -> pl.DataFrame:
    parts = []
    summaries = []
    for day in data.protocol.train_days:
        frame = pl.read_parquet(data.output / str(day) / f"features_{pool_name}.parquet")
        positive = informative(frame).select("request_id").unique()
        background = (
            pl.read_parquet(data.prepared / str(day) / "queries.parquet")
            .with_columns(pl.col("request_id").hash(seed=data.config.seed).alias("order"))
            .sort("order")
            .head(data.config.background_queries_per_day)
            .select("request_id")
        )
        keep = pl.concat([positive, background]).unique()
        selected = frame.join(keep, on="request_id", how="semi")
        parts.append(selected)
        summaries.append(
            {
                "day": day,
                "pool": pool_name,
                "scored_candidate_rows": frame.height,
                "positive_rows": frame["label"].sum(),
                "positive_groups": positive.height,
                "selected_classifier_rows": selected.height,
                "selected_classifier_groups": selected["request_id"].n_unique(),
            }
        )
    pl.DataFrame(summaries).write_csv(data.output / f"training_summary_{pool_name}.csv")
    return pl.concat(parts).sort("request_id", "item_id")


def fit_model(
    frame: pl.DataFrame, config: ResearchConfig, specification: dict[str, Any], directory: Path
) -> tuple[Any, dict[str, Any]]:
    columns = FEATURE_SETS[specification["features"]]
    grouped = specification["kind"] != "classifier"
    if grouped:
        frame = informative(frame)
    group_limit = specification.get("groups")
    if group_limit:
        ids = (
            frame.select("request_id")
            .unique()
            .with_columns(pl.col("request_id").hash(seed=config.seed).alias("order"))
            .sort("order")
            .head(group_limit)
            .select("request_id")
        )
        frame = frame.join(ids, on="request_id", how="semi")
    if specification.get("negative_count"):
        frame = sample_negatives(
            frame,
            specification["negative_count"],
            config.seed,
            hard=specification.get("hard", False),
        )
    frame = frame.sort("request_id", "item_id")
    details = {
        "train_rows": frame.height,
        "train_groups": frame["request_id"].n_unique(),
        "positive_rows": frame["label"].sum(),
        "training_selection": "retrieved-positive groups and fixed hash background for classifier",
    }
    if specification["kind"] == "lightgbm":
        mappings = {
            column: {value: index for index, value in enumerate(sorted(frame[column].unique()))}
            for column in columns
            if column in CAT_FEATURES
        }
        values = lightgbm_values(frame, columns, mappings)
        model = LGBMRanker(
            objective="lambdarank",
            n_estimators=config.iterations,
            learning_rate=config.learning_rate,
            num_leaves=31,
            min_child_samples=20,
            reg_lambda=1.0,
            random_state=config.seed,
            n_jobs=config.threads,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            lambdarank_truncation_level=10,
        )
        model.fit(
            values,
            frame["label"].to_numpy(),
            group=group_sizes(frame),
            categorical_feature=[columns.index(column) for column in mappings],
        )
        model.booster_.save_model(str(directory / "model.txt"))
        details["categories"] = mappings
    else:
        parameters = {
            "iterations": config.iterations,
            "depth": config.depth,
            "learning_rate": config.learning_rate,
            "random_seed": config.seed,
            "thread_count": config.threads,
            "verbose": False,
            "allow_writing_files": False,
        }
        if specification.get("balanced"):
            parameters["auto_class_weights"] = "Balanced"
        model = (
            CatBoostRanker(loss_function="YetiRank:mode=NDCG;top=10", **parameters)
            if grouped
            else CatBoostClassifier(loss_function="Logloss", **parameters)
        )
        pool = cat_pool(frame, columns, grouped=grouped)
        model.fit(pool)
        model.save_model(str(directory / "model.cbm"))
        importance = model.get_feature_importance(pool, type="PredictionValuesChange")
        pl.DataFrame({"feature": model.feature_names_, "importance": importance}).sort(
            "importance", descending=True
        ).write_csv(directory / "feature_importance.csv")
    return model, details


def lightgbm_values(
    frame: pl.DataFrame, columns: list[str], mappings: dict[str, dict[str, int]]
) -> np.ndarray:
    return (
        frame.select(
            [
                pl.col(column).replace_strict(mappings[column], default=-1)
                if column in mappings
                else pl.col(column)
                for column in columns
            ]
        )
        .to_numpy()
        .astype(np.float32)
    )


def run_models(data: Data, pool_name: str, specifications: list[dict[str, Any]]) -> None:
    config = data.config
    frame = train_frame(data, pool_name)
    result_path = data.output / "ranking_comparison.csv"
    records = pl.read_csv(result_path).to_dicts() if result_path.exists() else []
    completed = {record["name"] for record in records}
    client = MlflowClient(tracking_uri=config.tracking_uri)
    experiment = client.get_experiment_by_name(config.name)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(config.name)
    )
    for specification in specifications:
        name = f"{pool_name}_{specification['name']}"
        if name in completed:
            continue
        directory = data.output / "models" / name
        directory.mkdir(parents=True, exist_ok=True)
        run = client.create_run(
            experiment_id, tags={"mlflow.runName": name, "protocol": "temporal-full-v2"}
        )
        try:
            print(f"Training {name}", flush=True)
            start = perf_counter()
            model, details = fit_model(frame, config, specification, directory)
            fit_seconds = perf_counter() - start
            columns = FEATURE_SETS[specification["features"]]
            metadata = {
                "specification": specification,
                "details": details,
                "fit_seconds": fit_seconds,
            }
            (directory / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            split_frames = {"validation": [], "test": []}
            for day, role in data.protocol.schedule():
                if role == "train":
                    continue
                evaluation = pl.read_parquet(
                    data.output / str(day) / f"features_{pool_name}.parquet"
                )
                before = perf_counter()
                if specification["kind"] == "lightgbm":
                    scores = model.predict(
                        lightgbm_values(evaluation, columns, details["categories"])
                    )
                else:
                    pool = cat_pool(evaluation, columns, grouped=False)
                    scores = (
                        model.predict(pool, prediction_type="RawFormulaVal")
                        if specification["kind"] == "classifier"
                        else model.predict(pool)
                    )
                prediction_seconds = perf_counter() - before
                ranked = rank_predictions(evaluation, scores)
                q = pl.read_parquet(data.prepared / str(day) / "queries.parquet")
                t = pl.read_parquet(data.prepared / str(day) / "targets.parquet")
                metrics = query_metrics(q, t, ranked)
                metrics.write_parquet(directory / f"{day}_metrics.parquet")
                ranked.filter(pl.col("rank") <= 10).write_parquet(
                    directory / f"{day}_top10.parquet"
                )
                split_frames[role].append(metrics)
                record = {
                    "name": name,
                    "day": day,
                    "split": role,
                    "pool": pool_name,
                    **summarize_metrics(metrics),
                    "fit_seconds": fit_seconds,
                    "predict_seconds": prediction_seconds,
                    "run_id": run.info.run_id,
                }
                print(json.dumps(record), flush=True)
                records.append(record)
            for role, parts in split_frames.items():
                combined = pl.concat(parts)
                combined.write_parquet(directory / f"{role}_metrics.parquet")
                for metric, value in summarize_metrics(combined).items():
                    client.log_metric(run.info.run_id, f"{role}_{metric}", value)
            client.log_dict(run.info.run_id, metadata, "model.json")
            client.log_artifact(run.info.run_id, str(data.output / "experiment_training.json"))
            client.log_artifacts(run.info.run_id, str(directory), artifact_path="model")
            client.log_batch(
                run.info.run_id,
                params=[
                    Param("pool", pool_name),
                    Param("kind", specification["kind"]),
                    Param("features", specification["features"]),
                ],
            )
            client.set_terminated(run.info.run_id, status="FINISHED")
            pl.DataFrame(records).write_csv(result_path)
            del model
        except Exception:
            client.set_terminated(run.info.run_id, status="FAILED")
            raise


def specifications(data: Data, pool_name: str, *, studies: bool) -> list[dict[str, Any]]:
    result = [
        {"name": f"classifier_{feature_set}", "kind": "classifier", "features": feature_set}
        for feature_set in ["base", "intent", "no_week", "eda"]
    ]
    result += [
        {"name": "ranker_no_week", "kind": "ranker", "features": "no_week"},
        {"name": "lightgbm_no_week", "kind": "lightgbm", "features": "no_week"},
    ]
    if studies:
        count = informative(train_frame(data, pool_name))["request_id"].n_unique()
        for size in data.config.learning_curve_sizes:
            if size < count:
                result.append(
                    {
                        "name": f"ranker_groups_{size}",
                        "kind": "ranker",
                        "features": "no_week",
                        "groups": size,
                    }
                )
        for negatives, hard in [(20, False), (20, True), (50, True)]:
            result.append(
                {
                    "name": f"ranker_neg_{negatives}_{'hard' if hard else 'random'}",
                    "kind": "ranker",
                    "features": "no_week",
                    "negative_count": negatives,
                    "hard": hard,
                }
            )
        result.append(
            {
                "name": "classifier_balanced",
                "kind": "classifier",
                "features": "no_week",
                "balanced": True,
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/research.toml"))
    parser.add_argument("--pool", default="fixed")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--studies", action="store_true")
    args = parser.parse_args()
    if args.train_only and not args.prepare_only:
        raise ValueError("--train-only is a preparation stage, use --prepare-only")
    config = ResearchConfig.load(args.config)
    freeze(config, "training")
    data = Data(config)
    for day, role in data.protocol.schedule():
        if args.train_only and role != "train":
            continue
        prepare_day(data, day, args.pool)
    if not args.prepare_only:
        run_models(data, args.pool, specifications(data, args.pool, studies=args.studies))


if __name__ == "__main__":
    main()
