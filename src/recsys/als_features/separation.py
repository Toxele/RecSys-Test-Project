"""Query-matched ALS signal analysis without fitting additional models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from recsys.als_features.factors import FEATURES, KEYS, config
from recsys.expanded.config import write_json


def interval(rows: pl.DataFrame, column: str, seed: int = 42) -> dict:
    # Each query has equal weight; bootstrap units keep all queries of a user.
    queries = rows.group_by("request_id", "user_id").agg(pl.col(column).mean())
    groups = (
        queries.group_by("user_id")
        .agg(pl.col(column).sum().alias("total"), pl.len().alias("queries"))
        .sort("user_id")
    )
    sums, counts = groups["total"].to_numpy(), groups["queries"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(1000):
        sample = rng.integers(0, groups.height, groups.height)
        draws.append(float(sums[sample].sum() / counts[sample].sum()))
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "pairs": rows.height,
        "queries": queries.height,
        "users": groups.height,
        "query_mean": queries[column].mean(),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def paired_values(pairs: pl.DataFrame, values: pl.DataFrame) -> pl.DataFrame:
    result = pairs
    for side in ["positive", "negative"]:
        selected = values.rename(
            {
                "item_id": f"{side}_item_id",
                **{name: f"{side}_{name}" for name in values.columns if name not in KEYS},
            }
        )
        result = result.join(selected, on=["request_id", f"{side}_item_id"], validate="m:1")
    if result.height != pairs.height:
        raise ValueError("Missing matched candidate features")
    for feature, flag, alias in [
        (FEATURES[0], FEATURES[2], "dot"),
        (FEATURES[1], FEATURES[3], "cosine"),
    ]:
        a, b = pl.col(f"positive_{feature}"), pl.col(f"negative_{feature}")
        result = result.with_columns(
            ((pl.col(f"positive_{flag}") == 1) & (pl.col(f"negative_{flag}") == 1)).alias(
                f"{alias}_known"
            ),
            ((a > b).cast(pl.Float64) + 0.5 * (a == b).cast(pl.Float64)).alias(f"{alias}_win"),
        )
    positive = pl.col("positive_source_implicit_als_native") == 1
    negative = pl.col("negative_source_implicit_als_native") == 1
    return result.with_columns(
        pl.when(positive & negative)
        .then(pl.lit("both_native"))
        .when(~positive & ~negative)
        .then(pl.lit("both_outside"))
        .otherwise(pl.lit("mixed"))
        .alias("native_segment")
    )


def run() -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    pairs = pl.read_parquet(root / "matched_pairs.parquet")
    parts = []
    for day in cfg["validation_days"]:
        matched = pairs.filter(pl.col("day") == day)
        ids = pl.concat(
            [
                matched.select("request_id", pl.col(f"{side}_item_id").alias("item_id"))
                for side in ["positive", "negative"]
            ]
        ).unique()
        values = (
            pl.scan_parquet(root / str(day) / "features.parquet")
            .join(ids.lazy(), on=KEYS, how="semi")
            .collect()
        )
        native = (
            pl.scan_parquet(Path(cfg["integration_dir"]) / str(day) / "pool_als_1.parquet")
            .select(*KEYS, "source_implicit_als_native")
            .join(ids.lazy(), on=KEYS, how="semi")
            .collect()
        )
        values = values.join(native, on=KEYS, validate="1:1")
        q = pl.read_parquet(
            Path("artifacts/research-v1") / str(day) / "scored_queries.parquet",
            columns=["request_id", "user_id"],
        )
        parts.append(paired_values(matched, values).join(q, on="request_id", validate="m:1"))
    values = pl.concat(parts)
    values.write_parquet(root / "paired_factor_differences.parquet")
    results = []
    for band in ["all", "01-20", "21-50", "51-100", "101-300"]:
        ranked = values if band == "all" else values.filter(pl.col("rank_bin") == band)
        for segment in ["all", "both_native", "both_outside", "mixed"]:
            selected = (
                ranked if segment == "all" else ranked.filter(pl.col("native_segment") == segment)
            )
            for feature in ["dot", "cosine"]:
                available = selected.filter(pl.col(f"{feature}_known"))
                if not available.height:
                    continue
                results.append(
                    {
                        "rank_bin": band,
                        "native_segment": segment,
                        "feature": feature,
                        "eligible_pairs": selected.height,
                        **interval(available, f"{feature}_win"),
                    }
                )
    pl.DataFrame(results).write_csv(root / "paired_factor_separation.csv")
    joint = values.filter(pl.col("dot_known") & pl.col("cosine_known")).with_columns(
        ((pl.col("dot_win") == 1) & (pl.col("cosine_win") == 1)).alias("both_win"),
        ((pl.col("dot_win") == 1) & (pl.col("cosine_win") < 1)).alias("dot_only"),
        ((pl.col("dot_win") < 1) & (pl.col("cosine_win") == 1)).alias("cosine_only"),
        ((pl.col("dot_win") < 1) & (pl.col("cosine_win") < 1)).alias("neither_win"),
    )
    columns = ["both_win", "dot_only", "cosine_only", "neither_win"]
    joint.group_by("request_id").agg(pl.col(columns).mean()).select(
        pl.col(columns).mean()
    ).write_csv(root / "paired_factor_complementarity.csv")
    write_json(
        root / "separation.complete.json",
        {
            "matched_pairs": values.height,
            "control_read": False,
            "model_fits": 0,
            "weighting": "equal query, clustered user bootstrap, 1000 draws",
            "ties": "half win",
            "scope": "descriptive analysis of matched pairs, not ranking gain",
        },
    )
    print(
        pl.DataFrame(results).filter(
            (pl.col("rank_bin") == "all") & pl.col("native_segment").is_in(["all", "both_outside"])
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
