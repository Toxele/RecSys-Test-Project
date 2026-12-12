from __future__ import annotations

import json

import polars as pl

from recsys.benchmarks.data import Data
from recsys.benchmarks.retrieval import SCHEMA

WEIGHTS = {
    "weighted_p2_f1": {"personalized": 2.0, "fixed": 1.0},
    "weighted_p4_f1": {"personalized": 4.0, "fixed": 1.0},
    "weighted_p2_f1_c1": {"personalized": 2.0, "fixed": 1.0, "covisitation": 1.0},
    "weighted_p4_f1_c1": {"personalized": 4.0, "fixed": 1.0, "covisitation": 1.0},
}


def materialize(data: Data, day: int) -> list[str]:
    directory = data.output / str(day)
    frames = {
        source: pl.read_parquet(directory / f"{source}.parquet")
        for source in ["fixed", "personalized", "covisitation"]
    }
    frames["covisitation"] = frames["covisitation"].filter(pl.col("source") == "model")
    for name, weights in WEIGHTS.items():
        path = directory / f"{name}.parquet"
        if path.exists():
            continue
        values = pl.concat(
            [
                frames[source].select(
                    "request_id",
                    "item_id",
                    (weight / (data.config.rrf_offset + pl.col("rank"))).alias("score"),
                )
                for source, weight in weights.items()
            ]
        )
        ranked = (
            values.group_by("request_id", "item_id")
            .agg(pl.col("score").sum())
            .sort(["request_id", "score", "item_id"], descending=[False, True, False])
            .with_columns(
                pl.col("item_id").cum_count().over("request_id").cast(pl.Int64).alias("rank"),
                pl.lit("weighted_rrf").alias("source"),
            )
            .filter(pl.col("rank") <= 100)
            .select(list(SCHEMA))
        )
        ranked.write_parquet(path)
        (directory / f"{name}.complete.json").write_text(
            json.dumps({"weights": weights}), encoding="utf-8"
        )
    return list(WEIGHTS)
