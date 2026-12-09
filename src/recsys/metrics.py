import math

import polars as pl


def query_metrics(
    queries: pl.DataFrame, targets: pl.DataFrame, ranked: pl.DataFrame
) -> pl.DataFrame:
    """Use all eligible targets for IDCG, including targets missing from candidates."""
    counts = targets.group_by("request_id").len(name="relevant_items")
    hits = (
        ranked.join(
            targets.with_columns(pl.lit(1).alias("hit")), on=["request_id", "item_id"], how="left"
        )
        .with_columns(pl.col("hit").fill_null(0))
        .group_by("request_id")
        .agg(
            pl.col("hit").filter(pl.col("rank") <= 100).sum().alias("hits_100"),
            (pl.col("hit") / (pl.col("rank") + 1).log(2))
            .filter(pl.col("rank") <= 10)
            .sum()
            .alias("dcg_10"),
        )
    )
    ideal = pl.DataFrame(
        {
            "ideal_count": list(range(11)),
            "idcg": [
                sum((1 / math.log2(i + 1) for i in range(1, count + 1)), 0.0) for count in range(11)
            ],
        }
    )
    return (
        queries.select("request_id", "user_id")
        .join(counts, on="request_id", how="left")
        .join(hits, on="request_id", how="left")
        .with_columns(pl.col("relevant_items", "hits_100", "dcg_10").fill_null(0))
        .with_columns(pl.col("relevant_items").clip(upper_bound=10).alias("ideal_count"))
        .join(ideal, on="ideal_count", how="left")
        .with_columns(
            pl.when(pl.col("relevant_items") > 0)
            .then(pl.col("dcg_10") / pl.col("idcg"))
            .otherwise(0.0)
            .alias("ndcg_10"),
            pl.when(pl.col("relevant_items") > 0)
            .then(pl.col("hits_100") / pl.col("relevant_items"))
            .otherwise(0.0)
            .alias("recall_100"),
        )
        .sort("request_id")
    )


def summarize_metrics(metrics: pl.DataFrame) -> dict[str, float]:
    positive = metrics.filter(pl.col("relevant_items") > 0)
    return {
        "queries": float(metrics.height),
        "queries_with_targets": float(positive.height),
        "ndcg_10": float(metrics["ndcg_10"].mean() or 0),
        "ndcg_10_positive": float(positive["ndcg_10"].mean() or 0),
        "recall_100": float(metrics["recall_100"].mean() or 0),
        "recall_100_positive": float(positive["recall_100"].mean() or 0),
    }
