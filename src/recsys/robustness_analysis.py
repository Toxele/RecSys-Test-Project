"""Segment and availability diagnostics for the frozen robustness experiment."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np
import polars as pl

from recsys.als_features.factors import matrix_path
from recsys.baseline import paired_interval
from recsys.baseline_data import DAY_US
from recsys.expanded.config import write_json
from recsys.metrics import query_metrics
from recsys.robustness import CONFIG, KEYS


def band(column: str, a: int, b: int, labels: list[str]) -> pl.Expr:
    return (
        pl.when(pl.col(column) <= a)
        .then(pl.lit(labels[0]))
        .when(pl.col(column) <= b)
        .then(pl.lit(labels[1]))
        .otherwise(pl.lit(labels[2]))
    )


def target_contributions(
    metrics: pl.DataFrame, ranked: pl.DataFrame, targets: pl.DataFrame, field: str
) -> pl.DataFrame:
    """Use full-target IDCG so disjoint target contributions add to total NDCG."""
    return (
        targets.join(ranked.filter(pl.col("rank") <= 10), on=KEYS, how="left", validate="1:1")
        .with_columns((1 / (pl.col("rank") + 1).log(2)).fill_null(0).alias("dcg"))
        .group_by("request_id", field)
        .agg(pl.col("dcg").sum(), pl.len().alias("targets"))
        .join(metrics.select("request_id", "user_id", "idcg"), on="request_id", validate="m:1")
        .with_columns((pl.col("dcg") / pl.col("idcg")).alias("contribution"))
    )


def interval_values(rows: pl.DataFrame, total_queries: int, seed: int) -> dict:
    # Rows include every positive query, including zero contribution to this segment.
    grouped = (
        rows.group_by("user_id").agg(pl.col("delta").sum(), pl.len().alias("count")).sort("user_id")
    )
    values, counts = grouped["delta"].to_numpy(), grouped["count"].to_numpy()
    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(1000):
        indices = generator.integers(0, grouped.height, grouped.height)
        draws.append(float(values[indices].sum() / counts[indices].sum()))
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "global_delta": float(rows["delta"].sum() / total_queries),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def run() -> None:
    cfg = tomllib.loads(CONFIG.read_text())
    root = Path(cfg["output_dir"])
    days = [d for f in cfg["folds"] for d in f["evaluation_days"]]
    target_ids = pl.concat(
        [
            pl.read_parquet(
                Path("artifacts/temporal-full-v2") / str(d) / "targets.parquet", columns=["item_id"]
            )
            for d in days
        ]
    ).unique()
    inputs = [
        CONFIG,
        Path(__file__),
        Path("dataset/public_dataset/history.parquet"),
        Path("dataset/public_dataset/catalog.parquet"),
        *[Path("artifacts/temporal-full-v2") / str(d) / "targets.parquet" for d in days],
        *[Path("artifacts/research-v1") / str(d) / "user_history.parquet" for d in days],
    ]
    signature = {
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in inputs},
    }
    contract_path = root / "diagnostics" / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != signature:
        raise ValueError("Diagnostic inputs changed. Use a new diagnostic directory.")
    write_json(contract_path, signature)
    first_path = root / "diagnostics" / "first_observed.parquet"
    first_path.parent.mkdir(exist_ok=True, parents=True)
    if not first_path.exists():
        first = (
            pl.scan_parquet("dataset/public_dataset/history.parquet")
            .join(target_ids.lazy(), on="item_id", how="semi")
            .group_by("item_id")
            .agg(pl.col("event_time_offset_us").min().alias("first_us"))
            .collect(engine="streaming")
        )
        first.write_parquet(first_path)
    first = pl.read_parquet(first_path)
    market_sizes = (
        pl.scan_parquet("dataset/public_dataset/catalog.parquet")
        .group_by("microcat_id", "region_id")
        .len(name="market_catalog_items")
        .collect(engine="streaming")
    )
    query_rows, target_rows, availability, sizes = [], [], [], []
    for fold in cfg["folds"]:
        for day in fold["evaluation_days"]:
            paths = [root / fold["name"] / name for name in ["reference", "candidate"]]
            if not all((p / "result.json").exists() for p in paths):
                raise FileNotFoundError(f"Fold {fold['name']} is incomplete")
            metrics = [
                pl.read_parquet(p / f"{day}_metrics.parquet").filter(pl.col("relevant_items") > 0)
                for p in paths
            ]
            ranks = [pl.read_parquet(p / f"{day}_top10.parquet") for p in paths]
            temporal = Path("artifacts/temporal-full-v2") / str(day)
            legacy = Path("artifacts/research-v1") / str(day)
            q = pl.read_parquet(temporal / "queries.parquet").join(
                metrics[0].select("request_id"), on="request_id", how="semi"
            )
            targets = pl.read_parquet(temporal / "targets.parquet")
            history = pl.read_parquet(legacy / "user_history.parquet")
            if history["event_time_offset_us"].max() > day * DAY_US:
                raise ValueError("Future event in diagnostic history")
            users = history.group_by("user_id").agg(
                pl.col("item_id").n_unique().alias("user_items")
            )
            context = q.join(
                market_sizes, on=["microcat_id", "region_id"], how="left", validate="m:1"
            ).join(users, on="user_id", how="left", validate="m:1")
            if context.select(
                pl.any_horizontal(pl.col("market_catalog_items", "user_items").is_null()).any()
            ).item():
                raise ValueError("Missing query segment context")
            context = context.with_columns(
                band("market_catalog_items", 4999, 50000, ["<5000", "5000-50000", ">50000"]).alias(
                    "market_size"
                ),
                band("user_items", 20, 100, ["1-20", "21-100", ">100"]).alias("user_activity"),
            )
            for name, result in zip(["reference", "candidate"], metrics, strict=True):
                query_rows.append(
                    result.join(
                        context.select("request_id", "market_size", "user_activity"),
                        on="request_id",
                        validate="1:1",
                    ).with_columns(pl.lit(name).alias("model"), pl.lit(fold["name"]).alias("fold"))
                )
            target_context = targets.join(
                q.select("request_id", "user_id", "microcat_id", "region_id"),
                on="request_id",
                validate="m:1",
            ).join(first, on="item_id", how="left", validate="m:1")
            personal = (
                history.select("user_id", "item_id")
                .unique()
                .with_columns(pl.lit(True).alias("personal"))
            )
            target_context = target_context.join(
                personal, on=["user_id", "item_id"], how="left", validate="m:1"
            ).with_columns(
                pl.when(pl.col("personal").fill_null(False))
                .then(pl.lit("personal_history"))
                .when(pl.col("first_us") <= day * DAY_US)
                .then(pl.lit("other_history"))
                .otherwise(pl.lit("no_observed_history"))
                .alias("target_type")
            )
            scored = pl.read_parquet(legacy / "scored_queries.parquet")
            matrix, markets, classic, _ = matrix_path(day, scored)
            audience = (
                pl.scan_parquet(matrix)
                .group_by("market_id", "item_id")
                .agg(pl.col("user_id").n_unique().alias("audience"))
                .join(markets.lazy(), on="market_id")
                .select("microcat_id", "region_id", "item_id", "audience")
            )
            target_context = (
                target_context.lazy()
                .join(
                    audience, on=["microcat_id", "region_id", "item_id"], how="left", validate="m:1"
                )
                .collect()
                .with_columns(pl.col("audience").fill_null(0))
                .with_columns(
                    pl.when(pl.col("audience") == 0)
                    .then(pl.lit("0"))
                    .otherwise(band("audience", 5, 19, ["1-5", "6-19", "20+"]))
                    .alias("target_audience")
                )
            )
            target_context.write_parquet(root / "diagnostics" / f"{day}_targets.parquet")
            sizes.append(
                {
                    "day": day,
                    "audience_window_days": classic.fit_days,
                    "targets": targets.height,
                    "no_observed_history": target_context.filter(
                        pl.col("target_type") == "no_observed_history"
                    ).height,
                }
            )
            for field in ["target_type", "target_audience"]:
                for name, result, ranked in zip(
                    ["reference", "candidate"], metrics, ranks, strict=True
                ):
                    contributions = target_contributions(
                        result, ranked, target_context.select(*KEYS, field), field
                    )
                    if not np.isclose(contributions["contribution"].sum(), result["ndcg_10"].sum()):
                        raise ValueError("Target decomposition does not reproduce total NDCG")
                    target_rows.append(
                        contributions.rename({field: "segment"}).with_columns(
                            pl.lit(field).alias("dimension"),
                            pl.lit(name).alias("model"),
                            pl.lit(day).alias("day"),
                        )
                    )
            observed = target_context.filter(pl.col("first_us") <= day * DAY_US).select(KEYS)
            observed_q = q.join(observed.select("request_id").unique(), on="request_id", how="semi")
            conditional = [query_metrics(observed_q, observed, ranked) for ranked in ranks]
            availability.append(
                {
                    "day": day,
                    "queries": observed_q.height,
                    "targets": observed.height,
                    "reference": conditional[0]["ndcg_10"].mean(),
                    "candidate": conditional[1]["ndcg_10"].mean(),
                    **paired_interval(*conditional, cfg["seed"]),
                }
            )
            print(f"Analysed segments day={day}", flush=True)
    queries = pl.concat(query_rows)
    queries.write_parquet(root / "diagnostics" / "query_segments.parquet")
    totals = queries.filter(pl.col("model") == "reference").height
    rows = []
    for field in ["market_size", "user_activity"]:
        for segment in queries[field].unique().sort():
            parts = [
                queries.filter((pl.col("model") == name) & (pl.col(field) == segment))
                for name in ["reference", "candidate"]
            ]
            pair = paired_interval(*parts, cfg["seed"])
            rows.append(
                {
                    "dimension": field,
                    "segment": segment,
                    "queries": parts[0].height,
                    "users": parts[0]["user_id"].n_unique(),
                    "query_share": parts[0].height / totals,
                    "reference": parts[0]["ndcg_10"].mean(),
                    "candidate": parts[1]["ndcg_10"].mean(),
                    "global_delta": pair["delta_ndcg_10"] * parts[0].height / totals,
                    **pair,
                }
            )
    pl.DataFrame(rows).write_csv(root / "query_segments.csv")
    contributions = pl.concat(target_rows)
    contributions.write_parquet(root / "diagnostics" / "target_contributions.parquet")
    rows = []
    universe = queries.filter(pl.col("model") == "reference").select("request_id", "user_id")
    for dimension, segment in contributions.select("dimension", "segment").unique().iter_rows():
        selected = contributions.filter(
            (pl.col("dimension") == dimension) & (pl.col("segment") == segment)
        )
        pairs = universe
        for name in ["reference", "candidate"]:
            pairs = pairs.join(
                selected.filter(pl.col("model") == name).select(
                    "request_id", pl.col("contribution").alias(name)
                ),
                on="request_id",
                how="left",
                validate="1:1",
            ).with_columns(pl.col(name).fill_null(0))
        pairs = pairs.with_columns((pl.col("candidate") - pl.col("reference")).alias("delta"))
        rows.append(
            {
                "dimension": dimension,
                "segment": segment,
                "queries_with_segment": selected.filter(pl.col("model") == "reference").height,
                "targets": selected.filter(pl.col("model") == "reference")["targets"].sum(),
                "reference_contribution": pairs["reference"].mean(),
                "candidate_contribution": pairs["candidate"].mean(),
                **interval_values(pairs, totals, cfg["seed"]),
            }
        )
    pl.DataFrame(rows).write_csv(root / "target_segments.csv")
    pl.DataFrame(availability).write_csv(root / "observed_targets_diagnostic.csv")
    pl.DataFrame(sizes).write_csv(root / "target_counts.csv")
    write_json(root / "diagnostics.complete.json", {"days": days, "positive_queries": totals})


if __name__ == "__main__":
    run()
