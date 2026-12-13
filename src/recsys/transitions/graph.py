from __future__ import annotations

import polars as pl

from recsys.baseline_data import DAY_US

KEYS = ["request_id", "item_id"]
FEATURES = [
    "transition_forward_users_log",
    "transition_reverse_users_log",
    "transition_forward_probability",
    "transition_recency_hours",
]


def consecutive_views(views: pl.DataFrame, minutes: int) -> pl.DataFrame:
    """Keep exact adjacent views with unambiguous endpoints and a bounded gap."""
    time = "event_time_offset_us"
    ordered = (
        views.select("user_id", "item_id", time)
        .unique()
        .sort("user_id", time, "item_id")
        .with_columns(pl.len().over("user_id", time).alias("ties"))
        .with_columns(
            pl.col("item_id").shift().over("user_id").alias("from_item"),
            pl.col(time).shift().over("user_id").alias("from_us"),
            pl.col("ties").shift().over("user_id").alias("previous_ties"),
        )
    )
    return ordered.filter(
        (pl.col("ties") == 1)
        & (pl.col("previous_ties") == 1)
        & (pl.col("item_id") != pl.col("from_item"))
        & (pl.col(time) > pl.col("from_us"))
        & (pl.col(time) - pl.col("from_us") <= minutes * 60_000_000)
    ).select("user_id", "from_item", "item_id", "from_us", time)


def fit(edges: pl.DataFrame, day: int, cfg: dict) -> pl.DataFrame:
    cutoff = day * DAY_US
    recent = edges.filter(
        (pl.col("event_time_offset_us") <= cutoff)
        & (pl.col("from_us") > cutoff - cfg["window_days"] * DAY_US)
    )
    # One buyer contributes once to a directed pair in each historical window.
    pairs = recent.group_by("user_id", "from_item", "item_id").agg(
        pl.col("event_time_offset_us").max().alias("last_us")
    )
    graph = (
        pairs.with_columns(
            (2.0 ** (-(cutoff - pl.col("last_us")) / DAY_US / cfg["half_life_days"])).alias(
                "weight"
            )
        )
        .group_by("from_item", "item_id")
        .agg(pl.len().alias("users"), pl.col("weight").sum(), pl.col("last_us").max())
        .with_columns(pl.col("weight").sum().over("from_item").alias("outgoing_weight"))
        .with_columns(
            (pl.col("weight") / (pl.col("outgoing_weight") + cfg["shrinkage"])).alias(
                "probability"
            ),
            ((cutoff - pl.col("last_us")) / (DAY_US / 24)).alias("recency_hours"),
        )
    )
    return graph


def pair_features(queries: pl.DataFrame, pool: pl.DataFrame, graph: pl.DataFrame) -> pl.DataFrame:
    context = pool.select(KEYS).join(
        queries.select("request_id", pl.col("anchor_item_id").alias("from_item")),
        on="request_id",
        validate="m:1",
    )
    forward = graph.select(
        "from_item",
        "item_id",
        pl.col("users").log1p().alias(FEATURES[0]),
        pl.col("probability").alias(FEATURES[2]),
        pl.col("recency_hours").alias(FEATURES[3]),
    )
    reverse = graph.select(
        pl.col("item_id").alias("from_item"),
        pl.col("from_item").alias("item_id"),
        pl.col("users").log1p().alias(FEATURES[1]),
    )
    return (
        context.join(forward, on=["from_item", "item_id"], how="left", validate="m:1")
        .join(reverse, on=["from_item", "item_id"], how="left", validate="m:1")
        .with_columns(pl.col(FEATURES[:3]).fill_null(0), pl.col(FEATURES[3]).fill_null(10000))
        .select(*KEYS, *FEATURES)
    )


def retrieve(
    queries: pl.DataFrame,
    graph: pl.DataFrame,
    catalog: pl.DataFrame,
    contacts: pl.DataFrame,
    cfg: dict,
) -> pl.DataFrame:
    eligible = graph.filter(pl.col("users") >= cfg["minimum_users"]).join(
        catalog.select("item_id", "microcat_id", "region_id"), on="item_id", validate="m:1"
    )
    result = (
        queries.select("request_id", "user_id", "anchor_item_id", "microcat_id", "region_id")
        .join(
            eligible,
            left_on=["anchor_item_id", "microcat_id", "region_id"],
            right_on=["from_item", "microcat_id", "region_id"],
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(contacts.select("user_id", "item_id").unique(), on=["user_id", "item_id"], how="anti")
        .sort("request_id", "probability", "item_id", descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").cast(pl.Int64).alias("rank"))
        .filter(pl.col("rank") <= cfg["source_limit"])
        .select(*KEYS, "rank", pl.col("probability").alias("score"))
    )
    return result
