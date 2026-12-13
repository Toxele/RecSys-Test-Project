from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from recsys.als_features.factors import FEATURES, KEYS, config
from recsys.expanded.config import write_json

BASE = [
    "retrieval_rank",
    "retrieval_score",
    "source_implicit_als_rank",
    "views_7d",
    "messages_7d",
    "same_location",
]


def rank_bin() -> pl.Expr:
    return (
        pl.when(pl.col("retrieval_rank") <= 20)
        .then(pl.lit("01-20"))
        .when(pl.col("retrieval_rank") <= 50)
        .then(pl.lit("21-50"))
        .when(pl.col("retrieval_rank") <= 100)
        .then(pl.lit("51-100"))
        .otherwise(pl.lit("101-300"))
        .alias("rank_bin")
    )


def match(positive: pl.DataFrame, negative: pl.DataFrame) -> pl.DataFrame:
    """Nearest fusion score within query/bin and at most ten rank positions apart."""
    groups = negative.partition_by(["request_id", "rank_bin"], as_dict=True)
    rows = []
    for p in positive.sort("request_id", "retrieval_rank").iter_rows(named=True):
        group = groups.get((p["request_id"], p["rank_bin"]))
        if group is None:
            continue
        nearby = group.filter((pl.col("retrieval_rank") - p["retrieval_rank"]).abs() <= 10)
        if not nearby.height:
            continue
        n = (
            nearby.with_columns(
                (pl.col("retrieval_score") - p["retrieval_score"]).abs().alias("distance"),
                (pl.col("retrieval_rank") - p["retrieval_rank"]).abs().alias("rank_distance"),
            )
            .sort("distance", "rank_distance", "item_id")
            .row(0, named=True)
        )
        rows.append(
            {
                "request_id": p["request_id"],
                "positive_item_id": p["item_id"],
                "negative_item_id": n["item_id"],
                "rank_bin": p["rank_bin"],
            }
        )
    if not rows:
        raise ValueError("No matched comparisons")
    return pl.DataFrame(rows)


def run(include_factors: bool = False) -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    root.mkdir(exist_ok=True, parents=True)
    targets = pl.read_parquet("artifacts/error-analysis-v1/target_errors.parquet")
    comparisons, counts, matched_parts = [], [], []
    for day in cfg["validation_days"]:
        directory = Path(cfg["integration_dir"]) / str(day)
        pool = pl.read_parquet(directory / "pool_als_1.parquet").filter(pl.col("rank") <= 300)
        behavior = pl.read_parquet(directory / "lookup_als.parquet")
        frame = (
            pool.rename({"rank": "retrieval_rank", "score": "retrieval_score"})
            .join(behavior, on=KEYS)
            .with_columns(rank_bin())
        )
        columns = BASE.copy()
        if include_factors:
            frame = frame.join(pl.read_parquet(root / str(day) / "features.parquet"), on=KEYS)
            columns += FEATURES
            frame = frame.with_columns(
                pl.when(pl.col(FEATURES[2]) == 1)
                .then(pl.col(FEATURES[0]))
                .otherwise(None)
                .alias("dot_when_known"),
                pl.when(pl.col(FEATURES[3]) == 1)
                .then(pl.col(FEATURES[1]))
                .otherwise(None)
                .alias("cosine_when_known"),
            )
            columns += ["dot_when_known", "cosine_when_known"]
        # Personal history means any event in the full available pre-cutoff log.
        q = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
        events = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "user_history.parquet")
        personal = events.select("user_id", "item_id").unique()
        negative = (
            frame.filter(pl.col("label") == 0)
            .join(q.select("request_id", "user_id"), on="request_id")
            .join(personal, on=["user_id", "item_id"], how="anti")
        )
        other = targets.filter((pl.col("day") == day) & (pl.col("target_type") == "others"))
        positive = frame.join(other.select(KEYS), on=KEYS, how="semi")
        pairs = match(positive, negative)
        matched_parts.append(pairs.with_columns(pl.lit(day).alias("day")))
        if include_factors:
            for side in ["positive", "negative"]:
                pairs = pairs.join(
                    frame.select(
                        "request_id",
                        pl.col("item_id").alias(f"{side}_item_id"),
                        pl.col(FEATURES[2]).alias(f"{side}_dot_known"),
                        pl.col(FEATURES[3]).alias(f"{side}_cosine_known"),
                    ),
                    on=["request_id", f"{side}_item_id"],
                )
            pairs = pairs.with_columns(
                ((pl.col("positive_dot_known") == 1) & (pl.col("negative_dot_known") == 1)).alias(
                    "both_dot_known"
                ),
                (
                    (pl.col("positive_cosine_known") == 1) & (pl.col("negative_cosine_known") == 1)
                ).alias("both_cosine_known"),
            )
        for label, item_column in [
            ("positive", "positive_item_id"),
            ("negative", "negative_item_id"),
        ]:
            flags = ["both_dot_known", "both_cosine_known"] if include_factors else []
            selected = pairs.select(
                "request_id", pl.col(item_column).alias("item_id"), "rank_bin", *flags
            )
            values = selected.join(frame.select(*KEYS, *columns), on=KEYS)
            if include_factors:
                values = values.with_columns(
                    pl.when(pl.col("both_dot_known"))
                    .then(pl.col("dot_when_known"))
                    .otherwise(None)
                    .alias("dot_when_known"),
                    pl.when(pl.col("both_cosine_known"))
                    .then(pl.col("cosine_when_known"))
                    .otherwise(None)
                    .alias("cosine_when_known"),
                )
            # Mean within query first, then mean across queries in each rank band.
            equal_query = values.group_by("request_id", "rank_bin").agg(pl.col(columns).mean())
            for group in equal_query.partition_by("rank_bin"):
                comparisons.extend(
                    {
                        "day": day,
                        "rank_bin": group["rank_bin"][0],
                        "group": label,
                        "feature": column,
                        "queries": int(group[column].is_not_null().sum()),
                        "mean_equal_query": group[column].mean(),
                    }
                    for column in columns
                )
        for group in positive.partition_by("rank_bin"):
            band = group["rank_bin"][0]
            selected = pairs.filter(pl.col("rank_bin") == band)
            counts.append(
                {
                    "day": day,
                    "rank_bin": band,
                    "retrieved_other_targets": group.height,
                    "matched_pairs": selected.height,
                    "matched_queries": selected["request_id"].n_unique(),
                    "distinct_negative_pairs": selected.select("request_id", "negative_item_id")
                    .unique()
                    .height,
                }
            )
    pl.concat(matched_parts).write_parquet(root / "matched_pairs.parquet")
    pl.DataFrame(comparisons).write_csv(root / "rank_conditioned_comparison.csv")
    pl.DataFrame(counts).write_csv(root / "rank_conditioned_counts.csv")
    write_json(
        root / "matching.complete.json",
        {
            "include_factors": include_factors,
            "max_rank_distance": 10,
            "matching": "same query and rank bin, nearest RRF score, rank and item_id break ties",
            "negative_reuse_allowed": True,
            "weighting": "equal query within day and bin",
            "unlabeled_negative": True,
            "control_read": False,
            "matched_pairs": sum(x.height for x in matched_parts),
        },
    )
    print(
        json.dumps(
            {"matched_pairs": sum(x.height for x in matched_parts), "factors": include_factors}
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
