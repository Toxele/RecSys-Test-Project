from __future__ import annotations

import polars as pl

from recsys.baseline_data import DAY_US

KEYS = ["request_id", "item_id"]
MARKET = ["user_id", "microcat_id", "region_id"]
GEO = [
    "market_location_entropy",
    "market_locations",
    "candidate_location_share",
    "anchor_location_share",
    "candidate_location_seen",
    "candidate_location_recency_hours",
]
CONTEXT = [
    "market_views",
    "market_view_items",
    "market_recent_view_share",
    "market_week_item_share",
    "market_interest_share",
    "market_recency_hours",
    "market_favorite_items",
    "market_contact_items",
]
ALS = ["als_raw_score", "als_query_normalized", "als_gap_to_best"]
BLOCKS = {"geography": GEO, "market_context": CONTEXT, "als_scores": ALS}


def source_scores(source: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    native = source.filter(pl.col("source") == "model").select(*KEYS, "score")
    native = native.with_columns(
        pl.col("score").min().over("request_id").alias("min_score"),
        pl.col("score").max().over("request_id").alias("max_score"),
    )
    native = native.with_columns(
        pl.col("score").alias("als_raw_score"),
        (
            (pl.col("score") - pl.col("min_score"))
            / (pl.col("max_score") - pl.col("min_score") + 1e-12)
        ).alias("als_query_normalized"),
        (pl.col("score") - pl.col("max_score")).alias("als_gap_to_best"),
    )
    return (
        candidates.select(KEYS)
        .join(native.select(*KEYS, *ALS), on=KEYS, how="left")
        .with_columns(pl.col(ALS).fill_null(0))
    )


def build(
    events: pl.DataFrame,
    queries: pl.DataFrame,
    candidates: pl.DataFrame,
    catalog: pl.DataFrame,
    day: int,
    window: int,
) -> pl.DataFrame:
    cutoff = day * DAY_US
    if events.height and events["event_time_offset_us"].max() > cutoff:
        raise ValueError("Future event in diagnostic features")
    recent = events.filter(pl.col("event_time_offset_us") > cutoff - window * DAY_US)
    views = recent.filter(pl.col("event_type") == "view")
    user = views.group_by("user_id").agg(pl.col("item_id").n_unique().alias("global_items"))
    locations = views.group_by(*MARKET, "location_id").agg(
        pl.col("item_id").n_unique().alias("location_items"),
        pl.col("event_time_offset_us").max().alias("location_last"),
    )
    totals = locations.group_by(MARKET).agg(pl.col("location_items").sum().alias("location_total"))
    locations = locations.join(totals, on=MARKET).with_columns(
        (pl.col("location_items") / pl.col("location_total")).alias("location_share")
    )
    entropy = locations.group_by(MARKET).agg(
        (-(pl.col("location_share") * pl.col("location_share").log()).sum()).alias(
            "market_location_entropy"
        ),
        pl.len().alias("market_locations"),
    )
    activity = recent.group_by(MARKET).agg(
        (pl.col("event_type") == "view").sum().alias("market_views"),
        pl.col("item_id")
        .filter(pl.col("event_type") == "view")
        .n_unique()
        .alias("market_view_items"),
        ((pl.col("event_type") == "view") & (pl.col("event_time_offset_us") > cutoff - DAY_US))
        .sum()
        .alias("day_views"),
        pl.col("item_id")
        .filter(
            (pl.col("event_type") == "view")
            & (pl.col("event_time_offset_us") > cutoff - 7 * DAY_US)
        )
        .n_unique()
        .alias("week_items"),
        pl.col("event_time_offset_us")
        .filter(pl.col("event_type") == "view")
        .max()
        .alias("last_view"),
        pl.col("item_id")
        .filter(pl.col("event_type") == "favorite")
        .n_unique()
        .alias("market_favorite_items"),
        pl.col("item_id")
        .filter(pl.col("event_type") == "first_text_message")
        .n_unique()
        .alias("market_contact_items"),
    )
    context = (
        queries.select("request_id", *MARKET, "anchor_location_id")
        .join(activity, on=MARKET, how="left")
        .join(user, on="user_id", how="left")
        .join(entropy, on=MARKET, how="left")
        .join(
            locations.select(
                *MARKET,
                pl.col("location_id").alias("anchor_location_id"),
                pl.col("location_share").alias("anchor_location_share"),
            ),
            on=[*MARKET, "anchor_location_id"],
            how="left",
        )
        .with_columns(
            (pl.col("day_views") / pl.col("market_views").replace(0, None))
            .fill_null(0)
            .alias("market_recent_view_share"),
            (pl.col("week_items") / pl.col("market_view_items").replace(0, None))
            .fill_null(0)
            .alias("market_week_item_share"),
            (pl.col("market_view_items") / pl.col("global_items").replace(0, None))
            .fill_null(0)
            .alias("market_interest_share"),
            ((cutoff - pl.col("last_view")) / (DAY_US / 24))
            .fill_null(10000)
            .alias("market_recency_hours"),
        )
    )
    result = (
        candidates.select(KEYS)
        .join(catalog.select("item_id", "location_id"), on="item_id")
        .join(context, on="request_id")
        .join(
            locations.select(*MARKET, "location_id", "location_share", "location_last"),
            on=[*MARKET, "location_id"],
            how="left",
        )
        .with_columns(
            pl.col("location_share").fill_null(0).alias("candidate_location_share"),
            pl.col("location_last").is_not_null().cast(pl.Int8).alias("candidate_location_seen"),
            ((cutoff - pl.col("location_last")) / (DAY_US / 24))
            .fill_null(10000)
            .alias("candidate_location_recency_hours"),
        )
        .select(*KEYS, *GEO, *CONTEXT)
        .with_columns(pl.exclude(KEYS).fill_null(0))
    )
    if result.height != candidates.height or result.select(KEYS).is_duplicated().any():
        raise ValueError("Diagnostic features changed candidates")
    return result
