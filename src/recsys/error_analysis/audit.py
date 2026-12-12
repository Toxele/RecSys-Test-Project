from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from recsys.baseline_data import DAY_US
from recsys.error_analysis.features import KEYS, build
from recsys.expanded.config import write_json


def profiles() -> None:
    root = Path("artifacts/integration-v1")
    destination = Path("configs/profiles")
    destination.mkdir(exist_ok=True)
    costs = pl.read_csv(root / "report/cost_summary.csv")
    result = {}
    for role, name in [("quality", "F_full300"), ("efficient", "B_memory100")]:
        directory = root / "models" / name
        info = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        metrics = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        cost = costs.filter(pl.col("name") == name).row(0, named=True)
        digest = hashlib.sha256((directory / "model.txt").read_bytes()).hexdigest()
        text = (
            f'role = "{role}"\nexperiment_version = "integration-v1"\n'
            f'model_name = "{name}"\nmodel_path = "{directory.as_posix()}/model.txt"\n'
            f'metadata_path = "{directory.as_posix()}/model.json"\nmodel_sha256 = "{digest}"\n'
            f"candidate_limit = {info['spec']['limit']}\n"
            f"als = {str(info['spec']['family'] == 'als').lower()}\nmemory = true\n"
            f"validation_ndcg_10 = {metrics['ndcg_10_positive']}\n"
            f"validation_candidate_recall = {metrics['candidate_recall']}\n"
            'status = "validated offline; online serving not benchmarked"\n'
        )
        (destination / f"{role}.toml").write_text(text, encoding="utf-8")
        result[role] = {
            "spec": info["spec"],
            "model_sha256": digest,
            "metrics": metrics,
            "batch_cost": cost,
            "mlflow_run_id": info["run_id"],
        }
    write_json(Path("artifacts/error-analysis-v1/frozen_profiles.json"), result)


def cold(cfg: dict) -> None:
    root, raw = Path(cfg["output_dir"]), Path(cfg["data_dir"])
    marker = root / "cold.complete.json"
    if marker.exists():
        return
    print("Cold audit: load target context", flush=True)
    context = pl.read_parquet("artifacts/eda-checkpoint/history-v1/target_metrics.parquet").filter(
        (pl.col("variant") == "baseline") & (pl.col("target_type") == "no_events")
    )
    ids = context.select("item_id").unique()
    print(f"Cold audit: reuse first-event/contact caches for {ids.height} items", flush=True)
    contacts = pl.read_parquet("artifacts/temporal-full-v2/first_contacts.parquet").rename(
        {"first_contact_us": "contact_us"}
    )
    first = (
        pl.read_parquet("artifacts/research-v1/diagnostic_target_first_seen.parquet")
        .rename({"first_seen_us": "first_us"})
        .join(ids, on="item_id")
    )
    message_first = contacts.group_by("item_id").agg(
        pl.col("contact_us").min().alias("first_message_us")
    )
    first = first.join(message_first, on="item_id", how="left").with_columns(
        pl.when(pl.col("first_us") == pl.col("first_message_us"))
        .then(pl.lit("first_text_message_at_first_timestamp"))
        .otherwise(pl.lit("view_or_favorite"))
        .alias("first_types")
    )
    catalogue = pl.read_parquet(raw / "catalog.parquet")
    sizes = catalogue.group_by("microcat_id", "region_id").len(name="market_items")
    q = pl.concat(
        [
            pl.read_parquet(Path("artifacts/research-v1") / str(d) / "scored_queries.parquet")
            for d in cfg["validation_days"]
        ]
    )
    rows = (
        context.join(first, on="item_id")
        .join(contacts, on=["user_id", "item_id"])
        .join(catalogue, on="item_id")
        .join(sizes, on=["microcat_id", "region_id"])
        .join(q.select("request_id", "anchor_location_id"), on="request_id")
        .with_columns(
            ((pl.col("first_us") - pl.col("day") * DAY_US) / (DAY_US / 24)).alias(
                "hours_first_after_cutoff"
            ),
            ((pl.col("contact_us") - pl.col("first_us")) / 60e6).alias("minutes_first_to_contact"),
            (pl.col("location_id") == pl.col("anchor_location_id")).alias("same_anchor_location"),
        )
    )
    if rows.height != 6971 or rows["hours_first_after_cutoff"].min() <= 0:
        raise ValueError("Cold-target definition changed")
    if rows.filter(
        (pl.col("contact_us") <= pl.col("day") * DAY_US)
        | (pl.col("contact_us") > (pl.col("day") + 1) * DAY_US)
    ).height:
        raise ValueError("Contact outside fixed label window")
    rows.write_parquet(root / "cold_targets.parquet")
    # Full histories of deterministically sampled items, built by the earlier EDA.
    old = json.loads(
        Path("artifacts/research-v1/experiment_retrieval.json").read_text(encoding="utf-8")
    )
    for name, stats in old["protocol"]["input_stats"].items():
        file = raw / name
        if file.stat().st_size != stats["bytes"] or file.stat().st_mtime_ns != stats["mtime_ns"]:
            raise ValueError("Raw dataset differs from the EDA producer")
    samples = {
        "catalog": pl.read_parquet("artifacts/eda/cache/item_catalog-615fb04011d177e5.parquet"),
        "history": pl.read_parquet("artifacts/eda/cache/item_events-089ffab03c7c6bf4.parquet"),
    }
    for frame in samples.values():
        if not (frame["item_id"].hash(seed=42) % 100 == 0).all():
            raise ValueError("Wrong item-sampling cache")
    write_json(
        root / "sample_provenance.json",
        {
            "producer": "artifacts/eda/build_notebook.py",
            "sample_modulo": 100,
            "seed": 42,
            "raw_input_metadata_matches_frozen_producer": True,
            "hash_membership_verified": True,
            "first_event_type_precision": (
                "message-at-first-timestamp versus view-or-favorite; ties unresolved"
            ),
        },
    )
    sample_seen = (
        samples["history"]
        .group_by("item_id")
        .agg(pl.col("event_time_offset_us").min().alias("first_us"))
    )
    sample = samples["catalog"].join(sample_seen, on="item_id", how="left")
    sample.write_parquet(root / "catalog_item_sample.parquet")
    sample_summary = sample.group_by("microcat_id", "region_id").agg(
        pl.len().alias("sample_catalog_items"),
        pl.col("first_us").is_null().sum().alias("never_observed_items"),
    )
    sample_summary.write_csv(root / "catalog_unobserved_markets.csv")
    for group in ["day", "microcat_id", "region_id", "location_id"]:
        totals = (
            pl.read_parquet("artifacts/eda-checkpoint/history-v1/target_metrics.parquet")
            .filter(pl.col("variant") == "baseline")
            .join(catalogue, on="item_id")
        )
        denominators = totals.group_by(group).len(name="all_targets")
        table = rows.group_by(group).agg(
            pl.len().alias("cold_pairs"), pl.col("item_id").n_unique().alias("cold_items")
        )
        table.join(denominators, on=group).with_columns(
            (pl.col("cold_pairs") / pl.col("all_targets")).alias("cold_share")
        ).sort("cold_pairs", descending=True).write_csv(root / f"cold_by_{group}.csv")
    summary = {
        "pairs": rows.height,
        "unique_items": ids.height,
        "requests": rows["request_id"].n_unique(),
        "sample_catalog_items": sample.height,
        "sample_never_observed_items": sample["first_us"].null_count(),
        "first_event_also_message": rows.filter(
            pl.col("first_types").str.contains("first_text_message")
        ).height,
        "first_and_contact_same_timestamp": rows.filter(
            pl.col("minutes_first_to_contact") == 0
        ).height,
        "median_hours_first_after_cutoff": rows["hours_first_after_cutoff"].median(),
        "median_minutes_first_to_contact": rows["minutes_first_to_contact"].median(),
        "historical_availability_unknown_pairs": rows.height,
        "definitely_absent_at_historical_cutoff": 0,
        "definitely_present_from_events": 0,
        "sample_scope": "deterministic 1% item sample with all its events, no extrapolated counts",
    }
    write_json(root / "cold_summary.json", summary)
    write_json(marker, {"rows": rows.height})
    print(json.dumps(summary), flush=True)


def ranking(cfg: dict) -> None:
    root, integrated = Path(cfg["output_dir"]), Path(cfg["integration_dir"])
    if (root / "ranking.complete.json").exists():
        return
    catalogue = pl.read_parquet(Path(cfg["data_dir"]) / "catalog.parquet")
    context = pl.read_parquet("artifacts/eda-checkpoint/history-v1/target_metrics.parquet").filter(
        pl.col("variant") == "baseline"
    )
    pairs, requests, comparisons = [], [], []
    diagnostic_columns = [
        "retrieval_rank",
        "retrieval_score",
        "views_7d",
        "messages_7d",
        "same_location",
        "source_implicit_als_rank",
        "source_covisitation_rank",
        "source_personalized_rank",
        "source_memory_rank",
        "candidate_location_share",
        "market_location_entropy",
        "market_view_items",
        "market_interest_share",
    ]
    for day in cfg["validation_days"]:
        old = Path("artifacts/research-v1") / str(day)
        q, events = (
            pl.read_parquet(old / "scored_queries.parquet"),
            pl.read_parquet(old / "user_history.parquet"),
        )
        pool = pl.read_parquet(integrated / str(day) / "pool_als_1.parquet").filter(
            pl.col("rank") <= 300
        )
        additional = build(events, q, pool, catalogue, day, cfg["feature_days"])
        directory = root / str(day)
        directory.mkdir(exist_ok=True)
        additional.write_parquet(directory / "features.parquet")
        behavior = pl.read_parquet(integrated / str(day) / "lookup_als.parquet")
        ranked = pl.read_parquet(
            integrated / "models" / cfg["baseline_model"] / f"{day}_ranked.parquet"
        )
        ranked = ranked.rename({"rank": "model_rank", "score": "model_score"})
        frame = (
            pool.rename({"rank": "retrieval_rank", "score": "retrieval_score"})
            .join(behavior, on=KEYS)
            .join(additional, on=KEYS)
            .join(ranked, on=KEYS)
        )
        sizes = pool.group_by("request_id").len(name="pool_size")
        threshold = ranked.filter(pl.col("model_rank") == 10).select(
            "request_id", pl.col("model_score").alias("score_rank10")
        )
        frame = (
            frame.join(sizes, on="request_id")
            .join(threshold, on="request_id", how="left")
            .with_columns((pl.col("model_score") - pl.col("score_rank10")).alias("score_gap_to_10"))
        )
        target = (
            context.filter(pl.col("day") == day)
            .join(frame, on=KEYS, how="left")
            .with_columns(
                pl.when(pl.col("model_rank").is_null())
                .then(pl.lit("not_retrieved"))
                .when(pl.col("model_rank") > 10)
                .then(pl.lit("below_top10"))
                .when(pl.col("model_rank") > 3)
                .then(pl.lit("rank4_10"))
                .otherwise(pl.lit("rank1_3"))
                .alias("stage")
            )
        )
        pairs.append(target)
        others = target.filter(pl.col("target_type") == "others")
        requests.append(
            others.group_by("request_id", "user_id")
            .agg(
                pl.len().alias("goals"),
                pl.col("model_rank").is_not_null().sum().alias("retrieved"),
                (pl.col("model_rank") <= 10).fill_null(False).sum().alias("top10"),
                pl.col("score_gap_to_10").median(),
            )
            .with_columns(pl.lit(day).alias("day"))
        )
        personal = (
            events.select("user_id", "item_id")
            .unique()
            .with_columns(pl.lit(True).alias("personal"))
        )
        full = frame.join(q.select("request_id", "user_id"), on="request_id").join(
            personal, on=["user_id", "item_id"], how="left"
        )
        negatives = full.filter((pl.col("label") == 0) & ~pl.col("personal").fill_null(False))
        positive = others.filter(pl.col("model_rank").is_not_null())
        shared = positive.select("request_id").unique()
        for label, rows in [
            ("positive_other_history", positive),
            ("negative_no_personal_history", negatives.join(shared, on="request_id")),
        ]:
            by_query = rows.group_by("request_id").agg(pl.col(diagnostic_columns).mean())
            comparisons.extend(
                {
                    "day": day,
                    "group": label,
                    "feature": column,
                    "queries": by_query.height,
                    "mean_with_equal_query_weights": by_query[column].mean(),
                }
                for column in diagnostic_columns
            )
        print(f"Audited ranking day={day}", flush=True)
    targets = pl.concat(pairs, how="diagonal_relaxed")
    targets.write_parquet(root / "target_errors.parquet")
    pl.concat(requests).write_parquet(root / "collaborative_request_errors.parquet")
    pl.DataFrame(comparisons).write_csv(root / "paired_feature_comparison.csv")
    targets.group_by("target_type", "stage").len(name="pairs").write_csv(
        root / "ranking_stages.csv"
    )
    write_json(root / "ranking.complete.json", {"target_pairs": targets.height})
