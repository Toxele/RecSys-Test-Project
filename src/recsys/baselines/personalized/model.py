from __future__ import annotations

import math

import polars as pl

from recsys.baseline_data import DAY_US
from recsys.baselines.common import ClassicConfig


def make_profiles(
    events: pl.DataFrame,
    queries: pl.DataFrame,
    markets: pl.DataFrame,
    day: int,
    config: ClassicConfig,
) -> dict[str, list[tuple[int, float]]]:
    cutoff = day * DAY_US
    history = (
        events.filter(
            (pl.col("event_time_offset_us") <= cutoff)
            & (pl.col("event_time_offset_us") > cutoff - config.fit_days * DAY_US)
        )
        .join(markets, on=["microcat_id", "region_id"], how="inner")
        .group_by("user_id", "market_id", "item_id")
        .agg(pl.col("event_time_offset_us").max().alias("last_us"))
        .sort(
            ["user_id", "market_id", "last_us", "item_id"], descending=[False, False, True, False]
        )
        .with_columns(pl.col("item_id").cum_count().over("user_id", "market_id").alias("position"))
        .filter(pl.col("position") <= config.profile_items)
        .join(
            queries.select("request_id", "user_id", "market_id", "anchor_item_id"),
            on=["user_id", "market_id"],
            how="inner",
        )
    )
    output: dict[str, dict[int, float]] = {
        row["request_id"]: {int(row["anchor_item_id"]): config.anchor_weight}
        for row in queries.iter_rows(named=True)
    }
    for row in history.iter_rows(named=True):
        weight = (
            math.exp2(-(cutoff - row["last_us"]) / (DAY_US * config.half_life_days))
            / row["position"]
        )
        profile = output[row["request_id"]]
        item = int(row["item_id"])
        profile[item] = max(weight, profile.get(item, 0.0))
    return {request: list(values.items()) for request, values in output.items()}
