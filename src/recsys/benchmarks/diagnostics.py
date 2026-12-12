from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from recsys.baseline_data import DAY_US
from recsys.benchmarks.data import Data, ResearchConfig
from recsys.benchmarks.fusion import materialize
from recsys.benchmarks.retrieval import SOURCES, fuse, measure


def native_unions(data: Data, day: int) -> list[str]:
    directory = data.output / str(day)
    names = []
    for suffix, sources in [("light", SOURCES[:-1]), ("all", SOURCES)]:
        frames = []
        for source in sources:
            path = directory / f"{source}.parquet"
            if not (directory / f"{source}.complete.json").exists():
                break
            frame = pl.read_parquet(path)
            if source not in ["fixed", "popularity"]:
                frame = frame.filter(pl.col("source") == "model")
            frames.append(frame)
        else:
            name = f"union_native_{suffix}"
            if not (directory / f"{name}.parquet").exists():
                merged = fuse(frames, data.config.rrf_offset, 500)
                merged.write_parquet(directory / f"{name}_pool.parquet")
                merged.filter(pl.col("rank") <= 100).write_parquet(directory / f"{name}.parquet")
            names.extend([name, f"{name}_pool"])
    return names


def slices(
    data: Data, day: int, names: list[str], first_seen: pl.DataFrame
) -> list[dict[str, Any]]:
    directory = data.output / str(day)
    queries = pl.read_parquet(data.prepared / str(day) / "queries.parquet")
    targets = pl.read_parquet(directory / "targets.parquet")
    events = pl.read_parquet(directory / "user_history.parquet")
    user_stats = events.group_by("user_id").agg(pl.col("item_id").n_unique().alias("user_items"))
    sizes = data.catalog.group_by("microcat_id", "region_id").len(name="market_items")
    contexts = queries.join(user_stats, on="user_id", how="left").join(
        sizes, on=["microcat_id", "region_id"], how="left"
    )
    personally_seen = (
        events.select("user_id", "item_id")
        .unique()
        .with_columns(pl.lit(True).alias("personally_seen"))
    )
    target_context = (
        targets.join(queries.select("request_id", "user_id"), on="request_id")
        .join(personally_seen, on=["user_id", "item_id"], how="left")
        .join(first_seen, on="item_id", how="left")
        .with_columns(
            pl.when(pl.col("first_seen_us") > day * DAY_US)
            .then(pl.lit("globally_unseen"))
            .when(pl.col("personally_seen").fill_null(False))
            .then(pl.lit("personally_seen"))
            .otherwise(pl.lit("seen_by_others"))
            .alias("target_history")
        )
    )
    target_context.group_by("target_history").len().with_columns(
        pl.lit(day).alias("day")
    ).write_csv(directory / "target_history.csv")
    results = []
    fixed_hits = (
        pl.read_parquet(directory / "fixed.parquet")
        .filter(pl.col("rank") <= 100)
        .join(targets, on=["request_id", "item_id"], how="inner")
        .select("request_id", "item_id")
    )
    for name in names:
        ranked = pl.read_parquet(directory / f"{name}.parquet")
        hit_ids = (
            ranked.filter(pl.col("rank") <= 100)
            .join(targets, on=["request_id", "item_id"], how="inner")
            .select("request_id", "item_id")
        )
        merged = target_context.join(
            hit_ids.with_columns(pl.lit(1).alias("hit")), on=["request_id", "item_id"], how="left"
        ).with_columns(pl.col("hit").fill_null(0))
        history_rows = (
            merged.group_by("target_history")
            .agg(pl.len().alias("target_pairs"), pl.col("hit").sum().alias("hit_pairs"))
            .iter_rows(named=True)
        )
        results.extend(
            {
                "day": day,
                "method": name,
                "slice_type": "target_history",
                "slice": row["target_history"],
                "queries": None,
                "target_pairs": row["target_pairs"],
                "hit_pairs": row["hit_pairs"],
                "target_pair_hit_rate": row["hit_pairs"] / row["target_pairs"],
                "ndcg_10_positive": None,
                "recall_100_positive": None,
            }
            for row in history_rows
        )
        if not name.endswith("_pool"):
            metrics = (
                pl.read_parquet(directory / f"{name}_metrics.parquet")
                .filter(pl.col("relevant_items") > 0)
                .join(contexts.select("request_id", "user_items", "market_items"), on="request_id")
            )
            for variable, bins, labels in [
                ("user_items", [5, 20, 100], ["1-5", "6-20", "21-100", "100+"]),
                (
                    "market_items",
                    [1000, 10000, 100000],
                    ["up_to_1k", "1k-10k", "10k-100k", "100k+"],
                ),
            ]:
                grouped = metrics.with_columns(
                    pl.col(variable).cut(bins, labels=labels).alias("slice")
                )
                slice_rows = (
                    grouped.group_by("slice")
                    .agg(pl.len().alias("queries"), pl.col("ndcg_10", "recall_100").mean())
                    .iter_rows(named=True)
                )
                results.extend(
                    {
                        "day": day,
                        "method": name,
                        "slice_type": variable,
                        "slice": str(row["slice"]),
                        "queries": row["queries"],
                        "target_pairs": None,
                        "hit_pairs": None,
                        "target_pair_hit_rate": None,
                        "ndcg_10_positive": row["ndcg_10"],
                        "recall_100_positive": row["recall_100"],
                    }
                    for row in slice_rows
                )
        added = hit_ids.join(fixed_hits, on=["request_id", "item_id"], how="anti")
        (directory / f"{name}_incremental.json").write_text(
            json.dumps(
                {
                    "new_target_pairs_vs_fixed": added.height,
                    "new_queries_with_hits_vs_fixed": added.select("request_id")
                    .unique()
                    .join(fixed_hits.select("request_id").unique(), on="request_id", how="anti")
                    .height,
                }
            ),
            encoding="utf-8",
        )
    return results


def run(config: ResearchConfig) -> None:
    data = Data(config)
    days = [*data.protocol.validation_days, *data.protocol.test_days]
    target_ids = pl.concat(
        [
            pl.read_parquet(data.prepared / str(day) / "targets.parquet").select("item_id")
            for day in days
        ]
    ).unique()
    path = data.output / "diagnostic_target_first_seen.parquet"
    if not path.exists():
        first_seen = (
            pl.scan_parquet(data.raw / "history.parquet")
            .join(target_ids.lazy(), on="item_id", how="semi")
            .group_by("item_id")
            .agg(pl.col("event_time_offset_us").min().alias("first_seen_us"))
            .collect(engine="streaming")
        )
        first_seen.write_parquet(path)
    first_seen = pl.read_parquet(path)
    extra_records, slice_records = [], []
    for day in days:
        names = native_unions(data, day)
        names.extend(materialize(data, day))
        extra_records.extend(measure(data, day, names))
        regular = [
            *SOURCES,
            "union_light",
            "union_all",
            *[name for name in names if not name.endswith("_pool")],
        ]
        slice_records.extend(slices(data, day, regular, first_seen))
    existing = pl.read_csv(data.output / "retrieval_comparison.csv")
    combined = pl.concat(
        [existing, pl.DataFrame(extra_records, infer_schema_length=None)], how="diagonal_relaxed"
    ).unique(["day", "method"], keep="last")
    combined.write_csv(data.output / "retrieval_comparison.csv")
    pl.DataFrame(slice_records, infer_schema_length=None).write_csv(
        data.output / "retrieval_slices.csv"
    )
    summary = (
        combined.filter(~pl.col("method").str.ends_with("_pool"))
        .with_columns(
            pl.when(pl.col("day").is_in(data.protocol.validation_days))
            .then(pl.lit("validation"))
            .otherwise(pl.lit("test"))
            .alias("split")
        )
        .group_by("method", "split")
        .agg(
            pl.col("queries", "queries_with_targets").sum(),
            ((pl.col("ndcg_10") * pl.col("queries")).sum() / pl.col("queries").sum()).alias(
                "ndcg_10"
            ),
            *[
                (
                    (pl.col(metric) * pl.col("queries_with_targets")).sum()
                    / pl.col("queries_with_targets").sum()
                ).alias(metric)
                for metric in [
                    "ndcg_10_positive",
                    "recall_20_positive",
                    "recall_50_positive",
                    "recall_100_positive",
                    "oracle_ndcg_10_at_100_positive",
                ]
            ],
            pl.col("positive_groups_at_100").sum(),
        )
    )
    summary.write_csv(data.output / "retrieval_summary.csv")
    validation = summary.filter(pl.col("split") == "validation")
    validation = validation.with_columns(
        pl.col("recall_100_positive").round(12).alias("selection_recall")
    )
    cheap = (
        validation.filter(
            ~pl.col("method").is_in(["implicit_als", "union_all", "union_native_all"])
        )
        .sort(["selection_recall", "method"], descending=[True, False])
        .row(0, named=True)
    )
    best = validation.sort(["selection_recall", "method"], descending=[True, False]).row(
        0, named=True
    )
    selected = (
        best
        if best["recall_100_positive"] - cheap["recall_100_positive"]
        >= config.als_min_incremental_recall
        else cheap
    )
    (data.output / "selected_retrieval.json").write_text(
        json.dumps(
            {
                "selected": selected,
                "highest_validation_recall": best,
                "best_without_als": cheap,
                "als_min_incremental_recall": config.als_min_incremental_recall,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary, flush=True)


if __name__ == "__main__":
    run(ResearchConfig.load(Path("configs/experiments/research.toml")))
