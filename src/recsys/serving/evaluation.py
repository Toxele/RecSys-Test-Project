"""Summarize saved quality scores without refitting a model or retrieval sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from recsys.expanded.pools import coverage
from recsys.metrics import query_metrics, summarize_metrics


def ranking_metrics(
    queries: pl.DataFrame, targets: pl.DataFrame, ranked: pl.DataFrame
) -> pl.DataFrame:
    keys = ["request_id", "item_id"]
    if targets.select(keys).is_duplicated().any() or ranked.select(keys).is_duplicated().any():
        raise ValueError("Duplicated target or ranked candidate")
    if ranked.select("request_id", "rank").is_duplicated().any():
        raise ValueError("Duplicated rank")
    metrics = query_metrics(queries, targets, ranked)
    hits = (
        ranked.filter(pl.col("rank") <= 10)
        .join(targets, on=keys, how="inner")
        .group_by("request_id")
        .len(name="hits_10")
    )
    return (
        metrics.join(hits, on="request_id", how="left", validate="1:1")
        .with_columns(pl.col("hits_10").fill_null(0))
        .with_columns(
            pl.when(pl.col("relevant_items") > 0)
            .then(pl.col("hits_10") / pl.col("relevant_items"))
            .otherwise(0.0)
            .alias("recall_10")
        )
    )


def summary(metrics: pl.DataFrame) -> dict:
    positive = metrics.filter(pl.col("relevant_items") > 0)
    return {
        **summarize_metrics(metrics),
        "target_pairs": int(metrics["relevant_items"].sum()),
        "recall_10_positive": float(positive["recall_10"].mean() or 0),
        "recall_10_all_queries": float(metrics["recall_10"].mean() or 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-dir", type=Path, default=Path("artifacts/submission-stable-v1/validation")
    )
    parser.add_argument("--temporal-dir", type=Path, default=Path("artifacts/temporal-full-v2"))
    parser.add_argument("--integration-dir", type=Path)
    parser.add_argument("--pool-name", default="pool.parquet")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/submission-stable-v1/quality_metrics.json")
    )
    args = parser.parse_args()
    args.integration_dir = args.integration_dir or args.scores_dir
    pieces, retrieval, daily = [], [], []
    for day in [-4, -3]:
        queries = pl.read_parquet(args.temporal_dir / str(day) / "queries.parquet")
        targets = pl.read_parquet(args.temporal_dir / str(day) / "targets.parquet")
        scores = pl.read_parquet(args.scores_dir / str(day) / "scores.parquet")
        metrics = ranking_metrics(queries, targets, scores)
        if metrics["relevant_items"].sum() != targets.height:
            raise ValueError("Target denominator changed")
        pieces.append(metrics)
        daily.append({"day": day, **summary(metrics)})
        pool = pl.read_parquet(args.integration_dir / str(day) / args.pool_name)
        retrieval.extend(
            coverage(targets, pool, limit).with_columns(pl.lit(limit).alias("limit"))
            for limit in [100, 300]
        )
    candidate = pl.concat(retrieval)
    result = {
        "aggregation": "mean per query with targets, pooled across both validation days",
        "validation_days": [-4, -3],
        "ranking": summary(pl.concat(pieces)),
        "daily": daily,
        "retrieval": {
            f"recall_{limit}": candidate.filter(pl.col("limit") == limit)["candidate_recall"].mean()
            for limit in [100, 300]
        },
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
