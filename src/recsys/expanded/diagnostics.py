from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import polars as pl

from recsys.baseline import paired_interval
from recsys.baseline_data import DAY_US
from recsys.expanded.config import freeze, write_json
from recsys.expanded.data import ExpandedData


def verify_input_configs(data: ExpandedData) -> None:
    original = json.loads((data.legacy / "experiment_retrieval.json").read_text(encoding="utf-8"))
    checks = {}
    for kind, filename, expected in [
        ("protocol", data.config.protocol_config, original["protocol"]["config"]),
        ("classic", data.config.classic_config, original["classic_config"]),
    ]:
        path = Path(filename)
        content = path.read_bytes()
        if tomllib.loads(content.decode("utf-8")) != expected:
            raise ValueError(f"{kind} configuration changed since the frozen candidate producers")
        destination = data.output / "source/inputs" / f"{kind}.toml"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        checks[kind] = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
    write_json(data.output / "input_config_verification.json", checks)


def run(data: ExpandedData) -> None:
    if not (data.output / "selection.json").exists():
        raise ValueError("Control diagnostics require frozen validation selection")
    freeze(
        data.expanded,
        "diagnostics",
        ["__init__", "data", "resources", "pools", "models", "diagnostics"],
    )
    verify_input_configs(data)
    plan = json.loads((data.output / "plan.json").read_text(encoding="utf-8"))["models"]
    days = [*data.protocol.validation_days, *data.protocol.test_days]
    first_seen = pl.read_parquet(data.legacy / "diagnostic_target_first_seen.parquet")
    target_rows, query_rows = [], []
    market_sizes = data.catalog.group_by("microcat_id", "region_id").len(name="market_items")
    checked_snapshots = checked_populations = 0
    for day in days:
        q = pl.read_parquet(data.prepared / str(day) / "queries.parquet")
        t = pl.read_parquet(data.prepared / str(day) / "targets.parquet")
        events = data.history(day, data.selected(day)[0].select("user_id"))
        seen = (
            events.select("user_id", "item_id")
            .unique()
            .with_columns(pl.lit(True).alias("personal"))
        )
        viewed = (
            events.filter(pl.col("event_type") == "view")
            .select("user_id", "item_id")
            .unique()
            .with_columns(pl.lit(True).alias("previously_viewed"))
        )
        context = (
            t.join(q.select("request_id", "user_id"), on="request_id")
            .join(seen, on=["user_id", "item_id"], how="left")
            .join(viewed, on=["user_id", "item_id"], how="left")
            .join(first_seen, on="item_id", how="left")
            .with_columns(
                pl.when(pl.col("first_seen_us") > day * DAY_US)
                .then(pl.lit("no_prior_events"))
                .when(pl.col("personal").fill_null(False))
                .then(pl.lit("personal_history"))
                .otherwise(pl.lit("other_history"))
                .alias("target_history"),
                pl.col("previously_viewed").fill_null(False),
            )
        )
        user_sizes = events.group_by("user_id").agg(
            pl.col("item_id").n_unique().alias("user_items")
        )
        query_context = (
            q.join(user_sizes, on="user_id", how="left")
            .join(market_sizes, on=["microcat_id", "region_id"], how="left")
            .select("request_id", "user_items", "market_items")
        )
        split = "validation" if day in data.protocol.validation_days else "test"
        for spec in plan:
            directory = data.output / "models" / spec["name"]
            metrics = pl.read_parquet(directory / f"{split}_{day}_metrics.parquet")
            if metrics.height != q.height or metrics["request_id"].n_unique() != q.height:
                raise ValueError("Model evaluation changed the query population")
            if metrics["relevant_items"].sum() != t.height:
                raise ValueError("Model evaluation dropped eligible targets")
            checked_populations += 1
            top = pl.read_parquet(directory / f"{split}_{day}_top10.parquet")
            if top.select("request_id", "item_id").is_duplicated().any():
                raise ValueError("Duplicate recommendation")
            if spec["feature_tag"]:
                pool = pl.read_parquet(
                    data.output / str(day) / f"selected_{spec['family']}.parquet"
                )
            elif spec["family"] == "baseline":
                pool = pl.read_parquet(data.legacy / str(day) / "weighted_p2_f1.parquet")
            else:
                pool = pl.read_parquet(data.pool_path(day, spec["family"])).filter(
                    pl.col("rank") <= spec["limit"]
                )
            matched = (
                context.join(
                    pool.select("request_id", "item_id").with_columns(
                        pl.lit(1).alias("candidate_hit")
                    ),
                    on=["request_id", "item_id"],
                    how="left",
                )
                .join(
                    top.select("request_id", "item_id").with_columns(pl.lit(1).alias("top10_hit")),
                    on=["request_id", "item_id"],
                    how="left",
                )
                .with_columns(pl.col("candidate_hit", "top10_hit").fill_null(0))
            )
            for variable in ["target_history", "previously_viewed"]:
                target_group_rows = (
                    matched.group_by(variable)
                    .agg(pl.len().alias("target_pairs"), pl.col("candidate_hit", "top10_hit").sum())
                    .iter_rows(named=True)
                )
                target_rows.extend(
                    {
                        "day": day,
                        "split": split,
                        "name": spec["name"],
                        "slice_type": variable,
                        "slice": str(row[variable]),
                        "target_pairs": row["target_pairs"],
                        "candidate_hits": row["candidate_hit"],
                        "top10_hits": row["top10_hit"],
                    }
                    for row in target_group_rows
                )
            positive = metrics.filter(pl.col("relevant_items") > 0).join(
                query_context, on="request_id"
            )
            for variable, bins, labels in [
                ("user_items", [5, 20, 100], ["1-5", "6-20", "21-100", "100+"]),
                (
                    "market_items",
                    [1000, 10000, 100000],
                    ["up_to_1k", "1k-10k", "10k-100k", "100k+"],
                ),
            ]:
                grouped_rows = (
                    positive.with_columns(pl.col(variable).cut(bins, labels=labels).alias("slice"))
                    .group_by("slice")
                    .agg(pl.len().alias("queries"), pl.col("ndcg_10", "recall_100").mean())
                    .iter_rows(named=True)
                )
                query_rows.extend(
                    {
                        "day": day,
                        "split": split,
                        "name": spec["name"],
                        "slice_type": variable,
                        **row,
                    }
                    for row in grouped_rows
                )
    pl.DataFrame(target_rows).write_csv(data.output / "target_slices.csv")
    pl.DataFrame(query_rows).write_csv(data.output / "query_slices.csv")
    intervals = []
    reference = data.legacy / "models/weighted_p2_f1_sources_classifier_source_signals"
    for split, cutoffs in [
        ("validation", data.protocol.validation_days),
        ("test", data.protocol.test_days),
    ]:
        base = (
            pl.scan_parquet(reference / f"{split}_metrics.parquet")
            .filter(pl.col("relevant_items") > 0)
            .collect()
        )
        for spec in plan:
            compared = pl.concat(
                [
                    pl.scan_parquet(
                        data.output / "models" / spec["name"] / f"{split}_{day}_metrics.parquet"
                    )
                    .filter(pl.col("relevant_items") > 0)
                    .collect()
                    for day in cutoffs
                ]
            )
            intervals.append(
                {
                    "name": spec["name"],
                    "split": split,
                    **paired_interval(base, compared, data.config.seed),
                }
            )
    pl.DataFrame(intervals).write_csv(data.output / "paired_vs_baseline.csv")
    selector_rows = []
    for path in data.output.glob("*/features_cascade_*.complete.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["last_training_target_day"] > row["prediction_day"]:
            raise ValueError("Selector temporal leakage")
        selector_rows.append(
            {
                k: row[k]
                for k in [
                    "selector",
                    "last_training_target_day",
                    "prediction_day",
                    "rows_before",
                    "rows_after",
                    "positive_queries",
                    "recall_before",
                    "recall_after",
                    "oracle_after",
                ]
            }
        )
    pl.DataFrame(selector_rows).write_csv(data.output / "selector_coverage.csv")
    for day in data.protocol.train_days + days:
        for name in ["fixed", "popularity", "covisitation", "personalized", "implicit_als"]:
            try:
                info = data.source_metadata(day, name)
            except FileNotFoundError:
                continue
            if "max_input_us" in info:
                if info["max_input_us"] > day * DAY_US:
                    raise ValueError("Future event in source snapshot")
                checked_snapshots += 1
    write_json(
        data.output / "verification.json",
        {
            "population_checks": checked_populations,
            "source_snapshots_asof_checked": checked_snapshots,
            "selector_temporal_order_verified": True,
            "target_denominators_preserved": True,
            "control_opened_after_validation_selection": True,
        },
    )
