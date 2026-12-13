from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from recsys.baseline_data import DAY_US
from recsys.baselines.common import ClassicConfig
from recsys.benchmarks.data import features
from recsys.benchmarks.retrieval import SOURCES, fuse, predict_day
from recsys.expanded.config import write_json
from recsys.expanded.data import SOURCE_COLUMNS, ExpandedData
from recsys.expanded.resources import measure


def merge_sources(sources: dict[str, pl.DataFrame], *, offset: int) -> pl.DataFrame:
    native = [
        frame if name in ["fixed", "popularity"] else frame.filter(pl.col("source") == "model")
        for name, frame in sources.items()
    ]
    result = fuse(native, offset, 500)
    for name in ["fixed", "personalized", "covisitation", "implicit_als"]:
        if name not in sources:
            result = result.with_columns(
                pl.lit(101).alias(f"source_{name}_rank"),
                pl.lit(0).alias(f"source_{name}_native"),
            )
            continue
        frame = sources[name].select(
            "request_id",
            "item_id",
            pl.col("rank").alias(f"source_{name}_rank"),
            (pl.col("source") == "model").cast(pl.Int8).alias(f"source_{name}_native"),
        )
        result = result.join(frame, on=["request_id", "item_id"], how="left").with_columns(
            pl.col(f"source_{name}_rank").fill_null(101),
            pl.col(f"source_{name}_native").fill_null(0),
        )
    return result


def ensure_als(data: ExpandedData, day: int) -> None:
    try:
        data.source_path(day, "implicit_als")
        return
    except FileNotFoundError:
        pass
    classic = replace(
        ClassicConfig.load(Path(data.config.classic_config)), output_dir=str(data.output)
    )
    with measure(data.output, "fit_als_and_retrieve", day=day, cache_hit=False):
        predict_day(data, classic, day, ["implicit_als"])


def prepare_pool(data: ExpandedData, day: int, family: str) -> Path:
    path = data.pool_path(day, family)
    metadata = path.with_suffix(".complete.json")
    if path.exists() and metadata.exists():
        return path
    if family not in ["light", "als"]:
        raise ValueError(f"Unknown retrieval family {family}")
    data.verify_query_scope(day)
    methods = SOURCES if family == "als" else SOURCES[:-1]
    if family == "als":
        ensure_als(data, day)
    with measure(data.output, "merge_sources", day=day, family=family, cache_hit=False):
        frames = {name: pl.read_parquet(data.source_path(day, name)) for name in methods}
        for name in methods:
            info = data.source_metadata(day, name)
            if "max_input_us" in info and info["max_input_us"] > day * DAY_US:
                raise ValueError("Future event in a retrieval producer")
        ranked = merge_sources(frames, offset=data.config.rrf_offset)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.parquet")
        ranked.write_parquet(temporary)
        temporary.replace(path)
    write_json(metadata, {"day": day, "family": family, "sources": methods, "rows": ranked.height})
    return path


def assemble_features(data: ExpandedData, day: int, ranked: pl.DataFrame) -> pl.DataFrame:
    queries, targets, _ = data.selected(day)
    events = data.history(day, queries.select("user_id"))
    stats = data.item_stats(day)
    frame = features(ranked, queries, targets, stats, events, data.catalog, day)
    return frame.join(
        ranked.select(
            "request_id", "item_id", pl.col("rank").alias("candidate_rank"), *SOURCE_COLUMNS
        ),
        on=["request_id", "item_id"],
    )


def prepare_features(data: ExpandedData, day: int, family: str) -> Path:
    path = data.feature_path(day, family)
    metadata = path.with_suffix(".complete.json")
    if path.exists() and metadata.exists():
        return path
    pool = pl.read_parquet(prepare_pool(data, day, family))
    with measure(
        data.output, "assemble_features", day=day, family=family, candidate_rows=pool.height
    ):
        frame = assemble_features(data, day, pool)
        if frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
            raise ValueError("Null feature value")
        temporary = path.with_suffix(".tmp.parquet")
        frame.write_parquet(temporary)
        temporary.replace(path)
    write_json(metadata, {"rows": frame.height, "positive_rows": int(frame["label"].sum())})
    print(f"Features {family}, day={day}, rows={frame.height}", flush=True)
    return path


def coverage(targets: pl.DataFrame, ranked: pl.DataFrame, limit: int) -> pl.DataFrame:
    counts = targets.group_by("request_id").len(name="relevant_items")
    hits = (
        ranked.filter(pl.col("rank") <= limit)
        .join(targets, on=["request_id", "item_id"], how="inner")
        .group_by("request_id")
        .len(name="hits")
    )
    discounts = np.array(
        [sum(1 / math.log2(i + 1) for i in range(1, count + 1)) for count in range(11)]
    )
    frame = counts.join(hits, on="request_id", how="left").with_columns(pl.col("hits").fill_null(0))
    return frame.with_columns(
        (pl.col("hits") / pl.col("relevant_items")).alias("candidate_recall"),
        pl.Series(
            "oracle_ndcg_10",
            discounts[np.minimum(frame["hits"].to_numpy(), 10)]
            / discounts[np.minimum(frame["relevant_items"].to_numpy(), 10)],
        ),
    )


def retrieval_rows(data: ExpandedData, days: list[int]) -> list[dict[str, Any]]:
    rows = []
    for day in days:
        queries, targets, population = data.selected(day)
        for family in ["light", "als"]:
            pool = pl.read_parquet(prepare_pool(data, day, family))
            for limit in data.expanded.retrieval_limits:
                metrics = coverage(targets, pool, limit)
                sizes = (
                    queries.select("request_id")
                    .join(
                        pool.filter(pl.col("rank") <= limit).group_by("request_id").len(),
                        on="request_id",
                        how="left",
                    )["len"]
                    .fill_null(0)
                )
                rows.append(
                    {
                        "day": day,
                        "family": family,
                        "limit": limit,
                        "queries": population,
                        "positive_queries": metrics.height,
                        "candidate_recall": metrics["candidate_recall"].mean(),
                        "oracle_ndcg_10": metrics["oracle_ndcg_10"].mean(),
                        "positive_groups_found": (metrics["hits"] > 0).sum(),
                        "scored_queries": queries.height,
                        "candidate_rows": int(sizes.sum()),
                        "pool_size_p50": sizes.median(),
                        "pool_size_p90": sizes.quantile(0.9),
                        "pool_size_max": sizes.max(),
                        "queries_below_limit": (sizes < limit).sum(),
                        "size_scope": "all target queries plus fixed hash background sample",
                    }
                )
    return rows
