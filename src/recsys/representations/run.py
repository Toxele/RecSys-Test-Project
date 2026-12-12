from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from recsys.als_features.factors import KEYS, matrix_path
from recsys.als_features.separation import interval
from recsys.baseline_data import DAY_US
from recsys.expanded.config import write_json

ROOT = Path("artifacts/representation-eda-v1")
DAYS = [-4, -3]
MARKET = ["user_id", "microcat_id", "region_id"]
SOURCES = ["fixed", "popularity", "covisitation", "personalized", "memory"]


def market_sizes() -> pl.DataFrame:
    path = ROOT / "market_sizes.parquet"
    if not path.exists():
        pl.scan_parquet("dataset/public_dataset/catalog.parquet").group_by(
            "microcat_id", "region_id"
        ).len(name="market_catalog_items").collect().write_parquet(path)
    return pl.read_parquet(path)


def size_bin() -> pl.Expr:
    return (
        pl.when(pl.col("market_catalog_items") < 5000)
        .then(pl.lit("1_under_5000"))
        .when(pl.col("market_catalog_items") <= 50000)
        .then(pl.lit("2_5000_50000"))
        .otherwise(pl.lit("3_over_50000"))
        .alias("market_size_bin")
    )


def query_context(events: pl.DataFrame, queries: pl.DataFrame, day: int) -> pl.DataFrame:
    cutoff = day * DAY_US
    if events.height and events["event_time_offset_us"].max() > cutoff:
        raise ValueError("Future event in context")
    views = events.filter(
        (pl.col("event_type") == "view") & (pl.col("event_time_offset_us") > cutoff - 14 * DAY_US)
    )
    recent = views.filter(pl.col("event_time_offset_us") > cutoff - DAY_US)
    global_recent = recent.group_by("user_id").len(name="user_views_24h")
    local_recent = recent.group_by(MARKET).len(name="market_views_24h")
    local = views.group_by(MARKET).agg(
        pl.col("item_id").n_unique().alias("market_items_14d"),
        pl.col("event_time_offset_us").max().alias("market_last_view"),
    )
    return (
        queries.select("request_id", *MARKET)
        .join(global_recent, on="user_id", how="left")
        .join(local_recent, on=MARKET, how="left")
        .join(local, on=MARKET, how="left")
        .with_columns(
            pl.col("market_items_14d", "market_views_24h", "user_views_24h").fill_null(0),
            ((cutoff - pl.col("market_last_view")) / (DAY_US / 24)).alias("market_recency_hours"),
        )
        .with_columns(
            (pl.col("market_views_24h") / pl.col("user_views_24h").replace(0, None))
            .fill_null(0)
            .alias("market_share_24h")
        )
        .drop("market_last_view")
    )


def context_bins() -> list[pl.Expr]:
    return [
        pl.when(pl.col("market_recency_hours").is_null())
        .then(pl.lit("4_no_view_14d"))
        .when(pl.col("market_recency_hours") <= 0.25)
        .then(pl.lit("1_under_15min"))
        .when(pl.col("market_recency_hours") <= 1)
        .then(pl.lit("2_15min_1h"))
        .otherwise(pl.lit("3_over_1h"))
        .alias("recency_bin"),
        pl.when(pl.col("market_share_24h") <= 0.25)
        .then(pl.lit("1_under_25pct"))
        .when(pl.col("market_share_24h") <= 0.75)
        .then(pl.lit("2_25_75pct"))
        .otherwise(pl.lit("3_over_75pct"))
        .alias("concentration_bin"),
        pl.when(pl.col("market_items_14d") <= 3)
        .then(pl.lit("1_up_to_3"))
        .when(pl.col("market_items_14d") <= 10)
        .then(pl.lit("2_4_10"))
        .when(pl.col("market_items_14d") <= 50)
        .then(pl.lit("3_11_50"))
        .otherwise(pl.lit("4_over_50"))
        .alias("depth_bin"),
    ]


def popularity_bin(column: str) -> pl.Expr:
    return (
        pl.when(pl.col(column) == 0)
        .then(pl.lit("0_zero"))
        .when(pl.col(column) < 10)
        .then(pl.lit("1_1_9"))
        .when(pl.col(column) < 100)
        .then(pl.lit("2_10_99"))
        .when(pl.col(column) < 1000)
        .then(pl.lit("3_100_999"))
        .otherwise(pl.lit("4_1000plus"))
    )


def user_anchor() -> None:
    pairs = pl.read_parquet("artifacts/full-als-v1/paired_factor_differences.parquet")
    parts = []
    for day in DAYS:
        legacy = Path("artifacts/research-v1") / str(day)
        q = pl.read_parquet(legacy / "scored_queries.parquet")
        context = query_context(pl.read_parquet(legacy / "user_history.parquet"), q, day)
        selected = pairs.filter(pl.col("day") == day).join(
            context.drop("user_id"), on="request_id", validate="m:1"
        )
        stats = (
            pl.scan_parquet(Path("artifacts/research-v1/item_stats") / f"{day}.parquet")
            .select("item_id", "views_7d")
            .collect()
        )
        for side in ["positive", "negative"]:
            selected = selected.join(
                stats.rename({"item_id": f"{side}_item_id", "views_7d": f"{side}_views"}),
                on=f"{side}_item_id",
                how="left",
                validate="m:1",
            )
            selected = selected.with_columns(pl.col(f"{side}_views").fill_null(0))
        selected = selected.with_columns(
            popularity_bin("positive_views").alias("positive_pop_bin"),
            popularity_bin("negative_views").alias("negative_pop_bin"),
            *context_bins(),
        ).with_columns(
            (
                (pl.col("positive_pop_bin") == pl.col("negative_pop_bin"))
                & (
                    (pl.max_horizontal("positive_views", "negative_views") + 1)
                    / (pl.min_horizontal("positive_views", "negative_views") + 1)
                    <= 2
                )
            ).alias("popularity_controlled"),
            (pl.col("dot_win") - pl.col("cosine_win")).alias("user_minus_anchor"),
        )
        parts.append(selected)
    pairs = pl.concat(parts).filter(pl.col("dot_known") & pl.col("cosine_known"))
    pairs = pairs.join(
        market_sizes(), on=["microcat_id", "region_id"], validate="m:1"
    ).with_columns(size_bin())
    pairs = pairs.with_columns(
        pl.when((pl.col("dot_win") == 0.5) | (pl.col("cosine_win") == 0.5))
        .then(pl.lit("ties"))
        .when((pl.col("dot_win") == 1) & (pl.col("cosine_win") == 1))
        .then(pl.lit("both"))
        .when(pl.col("dot_win") == 1)
        .then(pl.lit("user_only"))
        .when(pl.col("cosine_win") == 1)
        .then(pl.lit("anchor_only"))
        .otherwise(pl.lit("neither"))
        .alias("agreement")
    )
    pairs.write_parquet(ROOT / "user_anchor_pairs.parquet")
    rows, agreement = [], []
    for scope in ["all", "popularity_controlled", "both_outside"]:
        selected = (
            pairs
            if scope == "all"
            else pairs.filter(
                pl.col("popularity_controlled")
                if scope == "popularity_controlled"
                else pl.col("native_segment") == "both_outside"
            )
        )
        for dimension in [
            "all",
            "recency_bin",
            "concentration_bin",
            "depth_bin",
            "rank_bin",
            "market_size_bin",
        ]:
            groups = (
                [("all", selected)]
                if dimension == "all"
                else [(group[dimension][0], group) for group in selected.partition_by(dimension)]
            )
            for value, group in groups:
                if not group.height:
                    continue
                rows.extend(
                    {
                        "scope": scope,
                        "dimension": dimension,
                        "bin": value,
                        "feature": feature,
                        **interval(group, feature),
                    }
                    for feature in ["dot_win", "cosine_win", "user_minus_anchor"]
                )
                by_query = group.group_by("request_id").agg(
                    [
                        (pl.col("agreement") == label).mean().alias(label)
                        for label in ["both", "user_only", "anchor_only", "neither", "ties"]
                    ]
                )
                agreement.append(
                    {
                        "scope": scope,
                        "dimension": dimension,
                        "bin": value,
                        "queries": by_query.height,
                        **by_query.drop("request_id").mean().row(0, named=True),
                    }
                )
    pl.DataFrame(rows).write_csv(ROOT / "user_anchor_comparison.csv")
    pl.DataFrame(agreement).write_csv(ROOT / "user_anchor_agreement.csv")
    print(f"User/anchor comparison: {pairs.height} identical known pairs", flush=True)


def source_path(day: int, name: str) -> Path:
    for folder in ["expanded-v1", "research-v1"]:
        path = Path("artifacts") / folder / str(day) / f"{name}.parquet"
        if path.with_suffix(".complete.json").exists() and path.exists():
            return path
    raise FileNotFoundError(f"Completed {name} source for day={day}")


def miss_reason() -> pl.Expr:
    als = pl.col("found_als")
    other = pl.any_horizontal([pl.col(f"found_{name}") for name in SOURCES])
    kept = pl.col("in_final300")
    return (
        pl.when(pl.col("target_type") == "no_events")
        .then(pl.lit("no_events"))
        .when(als & kept)
        .then(pl.lit("als_kept"))
        .when(als & ~kept)
        .then(pl.lit("als_displaced"))
        .when(other & kept)
        .then(pl.lit("other_kept"))
        .when(other & ~kept)
        .then(pl.lit("other_displaced"))
        .otherwise(pl.lit("not_found_known"))
        .alias("reason")
    )


def missed_targets() -> None:
    context = pl.read_parquet("artifacts/error-analysis-v1/target_errors.parquet")
    parts, source_rows = [], []
    for day in DAYS:
        q = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
        targets = context.filter(pl.col("day") == day).select(
            *KEYS, "user_id", "target_type", "cohort"
        )
        targets = targets.join(
            q.select("request_id", "microcat_id", "region_id"), on="request_id", validate="m:1"
        )
        for name in ["implicit_als", *SOURCES]:
            if name == "memory":
                source = pl.scan_parquet(
                    Path("artifacts/integration-v1") / str(day) / "memory.parquet"
                ).select(KEYS)
            else:
                source = pl.scan_parquet(source_path(day, name))
                if name not in ["fixed", "popularity"]:
                    source = source.filter(pl.col("source") == "model")
                source = source.select(KEYS)
            flag = "found_als" if name == "implicit_als" else f"found_{name}"
            source = (
                source.join(targets.select(KEYS).lazy(), on=KEYS, how="semi").unique().collect()
            )
            targets = targets.join(
                source.with_columns(pl.lit(True).alias(flag)), on=KEYS, how="left", validate="1:1"
            ).with_columns(pl.col(flag).fill_null(False))
        pool = (
            pl.scan_parquet(Path("artifacts/integration-v1") / str(day) / "pool_als_1.parquet")
            .filter(pl.col("rank") <= 300)
            .select(KEYS)
        )
        pool = pool.join(targets.select(KEYS).lazy(), on=KEYS, how="semi").collect()
        targets = targets.join(
            pool.with_columns(pl.lit(True).alias("in_final300")),
            on=KEYS,
            how="left",
            validate="1:1",
        ).with_columns(pl.col("in_final300").fill_null(False))
        matrix, _, _, _ = matrix_path(day, q)
        audience = (
            pl.scan_parquet(matrix)
            .join(targets.select("item_id").unique().lazy(), on="item_id", how="semi")
            .group_by("item_id")
            .agg(pl.col("user_id").n_unique().alias("audience_14d"))
            .collect()
        )
        stats = pl.read_parquet(
            Path("artifacts/research-v1/item_stats") / f"{day}.parquet",
            columns=["item_id", "views_7d"],
        )
        targets = (
            targets.join(audience, on="item_id", how="left", validate="m:1")
            .join(stats, on="item_id", how="left", validate="m:1")
            .with_columns(pl.col("audience_14d", "views_7d").fill_null(0))
        )
        targets = targets.with_columns(miss_reason(), pl.lit(day).alias("day"))
        any_found = pl.any_horizontal("found_als", *[f"found_{name}" for name in SOURCES])
        if targets.filter(pl.col("in_final300") & ~any_found).height:
            raise ValueError("Final candidate is absent from every registered source")
        parts.append(targets)
        source_rows.extend(
            {
                "day": day,
                "source": name,
                "targets_found": int(targets[f"found_{name}"].sum()),
                "extra_over_native_als": targets.filter(
                    pl.col(f"found_{name}") & ~pl.col("found_als")
                ).height,
                "extra_kept_final300": targets.filter(
                    pl.col(f"found_{name}") & ~pl.col("found_als") & pl.col("in_final300")
                ).height,
                "exclusive_extra": targets.filter(
                    pl.col(f"found_{name}")
                    & ~pl.col("found_als")
                    & ~pl.any_horizontal(
                        [pl.col(f"found_{other}") for other in SOURCES if other != name]
                    )
                ).height,
            }
            for name in SOURCES
        )
        print(f"ALS misses audited day={day}", flush=True)
    targets = pl.concat(parts)
    targets = targets.join(
        market_sizes(), on=["microcat_id", "region_id"], validate="m:1"
    ).with_columns(size_bin())
    targets.write_parquet(ROOT / "als_target_sources.parquet")
    targets.group_by("day", "reason").agg(
        pl.len().alias("pairs"),
        pl.col("item_id").n_unique().alias("items"),
        pl.col("audience_14d", "views_7d").median(),
    ).write_csv(ROOT / "als_miss_summary.csv")
    pl.DataFrame(source_rows).write_csv(ROOT / "als_extra_sources.csv")
    targets.with_columns(popularity_bin("views_7d").alias("view_popularity_bin")).group_by(
        "reason", "view_popularity_bin"
    ).len(name="pairs").write_csv(ROOT / "als_miss_popularity.csv")
    targets.group_by("reason", "market_size_bin").len(name="pairs").write_csv(
        ROOT / "als_miss_market_sizes.csv"
    )
    metrics = targets.group_by("request_id", "user_id").agg(
        pl.col("found_als").mean().alias("native_als_recall"),
        pl.col("in_final300").mean().alias("final300_recall"),
        *[
            (pl.col("reason") == label).mean().alias(label)
            for label in ["other_kept", "other_displaced", "not_found_known", "no_events"]
        ],
    )
    metrics.write_parquet(ROOT / "als_query_coverage.parquet")
    write_json(
        ROOT / "coverage_intervals.json",
        {
            column: interval(metrics, column)
            for column in metrics.columns
            if column not in ["request_id", "user_id"]
        },
    )


def run() -> None:
    ROOT.mkdir(exist_ok=True, parents=True)
    user_anchor()
    missed_targets()
    files = [*Path("src/recsys/representations").glob("*.py")]
    write_json(
        ROOT / "complete.json",
        {
            "validation_days": DAYS,
            "control_read": False,
            "model_fits": 0,
            "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "pairing": (
                "identical pairs with both signals available; popularity control "
                "keeps same view bin and max (views+1) ratio 2"
            ),
            "audience": "unique users with any interaction in the dated 14-day ALS matrix",
        },
    )


if __name__ == "__main__":
    run()
