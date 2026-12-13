from __future__ import annotations

import polars as pl

from recsys.als_features.factors import similarities
from recsys.baseline_data import FEATURE_SETS
from recsys.benchmarks.data import features
from recsys.expanded.pools import merge_sources
from recsys.integration.data import KEYS, SOURCE_FEATURES, combine
from recsys.releases import sha256 as sha256
from recsys.serving.profile import Profile as Profile


def fuse_sources(sources: dict[str, pl.DataFrame], memory: pl.DataFrame) -> pl.DataFrame:
    pool = merge_sources(sources, offset=60)
    for source in ["fixed", "popularity"]:
        names = [f"source_{source}_{kind}" for kind in ["rank", "native"]]
        pool = pool.drop([c for c in names if c in pool.columns]).join(
            sources[source].select(
                *KEYS,
                pl.col("rank").alias(names[0]),
                (pl.col("source") == "model").cast(pl.Int8).alias(names[1]),
            ),
            on=KEYS,
            how="left",
            validate="1:1",
        )
    return combine(pool, memory, enabled=True, limit=300, offset=60)


def make_features(
    queries: pl.DataFrame,
    pool: pl.DataFrame,
    events: pl.DataFrame,
    stats: pl.DataFrame,
    catalog: pl.DataFrame,
    day: int,
    markets: pl.DataFrame,
    users: pl.DataFrame,
    items: pl.DataFrame,
) -> pl.DataFrame:
    if events["event_time_offset_us"].max() > day * 86_400_000_000:
        raise ValueError("Future event in inference features")
    # Labels are deliberately absent from the feature-building API.
    empty_targets = pl.DataFrame(
        schema={"request_id": pl.String, "item_id": catalog.schema["item_id"]}
    )
    behavior = features(pool, queries, empty_targets, stats, events, catalog, day)
    factor_features = similarities(queries, pool, markets, users, items, 100000)
    result = (
        behavior.select(*KEYS, *FEATURE_SETS["no_week"], "retrieval_score")
        .join(pool.select(*KEYS, *SOURCE_FEATURES, "memory_strength"), on=KEYS, validate="1:1")
        .join(factor_features, on=KEYS, validate="1:1")
    )
    if result.height != pool.height or result.select(KEYS).is_duplicated().any():
        raise ValueError("Feature building changed candidate membership")
    return result
