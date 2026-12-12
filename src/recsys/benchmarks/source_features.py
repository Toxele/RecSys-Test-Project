from __future__ import annotations

import polars as pl
from mlflow import MlflowClient

from recsys.baseline_data import FEATURE_SETS
from recsys.benchmarks.data import Data, freeze
from recsys.benchmarks.training import run_models

FEATURE_NAME = "source_signals_v1"
SOURCE_COLUMNS = [
    "retrieval_score",
    "source_fixed_rank",
    "source_personalized_rank",
    "source_covisitation_rank",
    "source_personalized_native",
    "source_covisitation_native",
]


def register() -> None:
    # Explicit experiment registration leaves every legacy feature set unchanged.
    FEATURE_SETS[FEATURE_NAME] = [*FEATURE_SETS["no_week"], *SOURCE_COLUMNS]


def augment(data: Data, pool: str) -> str:
    tagged_pool = f"{pool}_sources"
    for day, _ in data.protocol.schedule():
        directory = data.output / str(day)
        path = directory / f"features_{tagged_pool}.parquet"
        if path.exists():
            continue
        frame = pl.read_parquet(directory / f"features_{pool}.parquet")
        for source in ["fixed", "personalized", "covisitation"]:
            ranked = pl.read_parquet(directory / f"{source}.parquet")
            expressions = ["request_id", "item_id", pl.col("rank").alias(f"source_{source}_rank")]
            if source != "fixed":
                expressions.append(
                    (pl.col("source") == "model").cast(pl.Int8).alias(f"source_{source}_native")
                )
            frame = frame.join(ranked.select(expressions), on=["request_id", "item_id"], how="left")
        frame = frame.with_columns(
            pl.col(
                "source_fixed_rank", "source_personalized_rank", "source_covisitation_rank"
            ).fill_null(101),
            pl.col("source_personalized_native", "source_covisitation_native").fill_null(0),
        )
        frame.sort("request_id", "item_id").write_parquet(path)
    return tagged_pool


def run(data: Data, pool: str) -> None:
    freeze(data.config, "source_features")
    register()
    tagged = augment(data, pool)
    run_models(
        data,
        tagged,
        [{"name": "classifier_source_signals", "kind": "classifier", "features": FEATURE_NAME}],
    )
    rows = pl.read_csv(data.output / "ranking_comparison.csv").filter(pl.col("pool") == tagged)
    client = MlflowClient(tracking_uri=data.config.tracking_uri)
    for run_id in rows["run_id"].unique():
        client.log_artifact(run_id, str(data.output / "experiment_source_features.json"))
        client.log_artifacts(
            run_id, str(data.output / "source/source_features"), artifact_path="source_features"
        )
