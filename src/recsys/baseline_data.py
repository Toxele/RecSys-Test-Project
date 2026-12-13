from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import polars as pl

DAY_US = 86_400_000_000
BASE_FEATURES = [
    "views_7d",
    "favorites_7d",
    "messages_7d",
    "anchor_views_7d",
    "user_events",
    "user_items",
    "pop_rank",
    "recent_rank",
    "microcat_id",
    "region_id",
]
INTENT_FEATURES = [
    "pair_views",
    "pair_favorites",
    "pair_recency_hours",
    "same_location",
    "user_active_days",
    "user_recency_hours",
]
TIME_FEATURES = ["views_1d", "messages_1d", "views_same_phase", "view_trend", "week_phase"]
FEATURE_SETS = {
    "base": BASE_FEATURES,
    "eda": BASE_FEATURES + INTENT_FEATURES + TIME_FEATURES,
    "intent": BASE_FEATURES + INTENT_FEATURES,
    "no_week": BASE_FEATURES + INTENT_FEATURES + ["views_1d", "messages_1d", "view_trend"],
}
CAT_FEATURES = ["microcat_id", "region_id", "week_phase"]


@dataclass(frozen=True)
class BaselineConfig:
    name: str
    data_dir: str
    output_dir: str
    tracking_uri: str
    train_days: list[int]
    validation_days: list[int]
    test_days: list[int]
    sample_modulo: int
    max_queries: int
    anchor_hours: int
    candidate_budget: int
    popular_pool: int
    recent_pool: int
    iterations: int
    depth: int
    learning_rate: float
    threads: int
    seed: int
    prepared_dir: str | None = None

    @classmethod
    def load(cls, path: Path) -> BaselineConfig:
        with path.open("rb") as source:
            config = cls(**tomllib.load(source))
        if max(config.train_days) + 1 >= min(config.validation_days):
            raise ValueError("Training target windows must precede validation with a gap")
        if max(config.validation_days) + 1 > min(config.test_days):
            raise ValueError("Validation target windows must end before the test cutoff")
        if max(config.test_days) > -1 or config.candidate_budget < 10:
            raise ValueError("Incomplete target window or candidate budget below 10")
        return config


def dataset_manifest(config: BaselineConfig) -> dict[str, object]:
    path = Path(config.output_dir) / "dataset.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    files = [
        Path(config.data_dir) / f"{name}.parquet" for name in ("catalog", "history", "requests")
    ]
    stats = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in files}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["stats"] == stats:
            return previous
    hashes = {}
    for source in files:
        with source.open("rb") as stream:
            hashes[source.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {"stats": stats, "sha256": hashes}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _cache_key(config: BaselineConfig, manifest: dict[str, object]) -> str:
    preparation = {
        name: getattr(config, name)
        for name in (
            "data_dir",
            "sample_modulo",
            "max_queries",
            "anchor_hours",
            "candidate_budget",
            "popular_pool",
            "recent_pool",
            "seed",
        )
    }
    payload = {"preparation": preparation, "dataset": manifest, "polars": pl.__version__}
    code = Path(__file__).read_bytes()
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode() + code).hexdigest()[:16]


def prepare_snapshot(
    events: pl.DataFrame,
    lookup: pl.DataFrame,
    config: BaselineConfig,
    day: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    cutoff = day * DAY_US
    past = events.filter(pl.col("event_time_offset_us") <= cutoff)
    contacts = (
        past.filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id")
        .unique()
    )
    queries = (
        past.filter(
            (pl.col("event_type") == "view")
            & (pl.col("event_time_offset_us") > cutoff - config.anchor_hours * DAY_US // 24)
        )
        .select("user_id", "item_id", "event_time_offset_us")
        .sort("user_id", "event_time_offset_us", "item_id")
        .unique(["user_id", "item_id"], keep="last")
        .join(lookup, on="item_id", how="inner")
        .drop_nulls(["microcat_id", "region_id"])
        .rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"})
        .sort(
            ["user_id", "microcat_id", "region_id", "event_time_offset_us", "anchor_item_id"],
            descending=[False, False, False, True, False],
        )
        .unique(["user_id", "microcat_id", "region_id"], keep="first", maintain_order=True)
        .with_columns(
            pl.struct("user_id", "anchor_item_id").hash(seed=config.seed).alias("sample_order")
        )
        .sort("sample_order")
        .head(config.max_queries)
        .with_columns(
            pl.format(f"{day}:{{}}:{{}}", pl.col("user_id"), pl.col("anchor_item_id")).alias(
                "request_id"
            )
        )
    )
    if queries.is_empty():
        raise ValueError(f"No queries at cutoff {day}")
    future = (
        events.filter(
            (pl.col("event_time_offset_us") > cutoff)
            & (pl.col("event_time_offset_us") <= cutoff + DAY_US)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
    )
    targets = (
        future.join(contacts, on=["user_id", "item_id"], how="anti")
        .join(lookup, on="item_id", how="inner")
        .join(
            queries.select("request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("request_id", "item_id")
        .unique()
        .sort("request_id", "item_id")
    )
    history = pl.scan_parquet(Path(config.data_dir) / "history.parquet")
    recent = history.filter(
        (pl.col("event_time_offset_us") > cutoff - 21 * DAY_US)
        & (pl.col("event_time_offset_us") <= cutoff)
    ).select("item_id", "event_type", "event_time_offset_us")
    first_day = (
        history.select(pl.col("event_time_offset_us").min()).collect(engine="streaming").item()
        // DAY_US
    )
    phase_days = max(1, min(3, (day - first_day) // 7))
    item_stats = (
        recent.group_by("item_id")
        .agg(
            *[
                (
                    (pl.col("event_type") == event)
                    & (pl.col("event_time_offset_us") > cutoff - days * DAY_US)
                )
                .sum()
                .alias(name)
                for event, days, name in (
                    ("view", 7, "views_7d"),
                    ("favorite", 7, "favorites_7d"),
                    ("first_text_message", 7, "messages_7d"),
                    ("view", 1, "views_1d"),
                    ("first_text_message", 1, "messages_1d"),
                )
            ],
            (
                (pl.col("event_type") == "view")
                & ((pl.col("event_time_offset_us") // DAY_US) % 7 == day % 7)
            )
            .sum()
            .alias("views_same_phase"),
        )
        .with_columns(pl.col("views_same_phase") / phase_days)
        .join(pl.scan_parquet(Path(config.data_dir) / "catalog.parquet"), on="item_id", how="inner")
        .collect(engine="streaming")
    )
    popular = (
        item_stats.filter(pl.col("views_7d") > 0)
        .drop_nulls(["microcat_id", "region_id"])
        .sort(
            ["microcat_id", "region_id", "views_7d", "item_id"],
            descending=[False, False, True, False],
        )
        .with_columns(
            pl.col("item_id").cum_count().over("microcat_id", "region_id").alias("pop_rank")
        )
        .filter(pl.col("pop_rank") <= config.popular_pool)
        .join(queries, on=["microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(contacts, on=["user_id", "item_id"], how="anti")
        .select(
            "request_id",
            "user_id",
            "item_id",
            "location_id",
            "pop_rank",
            pl.lit(None, dtype=pl.UInt32).alias("recent_rank"),
        )
    )
    pair_stats = past.group_by("user_id", "item_id").agg(
        (pl.col("event_type") == "view").sum().alias("pair_views"),
        (pl.col("event_type") == "favorite").sum().alias("pair_favorites"),
        pl.col("event_time_offset_us")
        .filter(pl.col("event_type") == "view")
        .max()
        .alias("last_view"),
    )
    personal = (
        pair_stats.filter(pl.col("pair_views") > 0)
        .join(lookup, on="item_id", how="inner")
        .join(queries, on=["user_id", "microcat_id", "region_id"], how="inner")
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(contacts, on=["user_id", "item_id"], how="anti")
        .sort(["request_id", "last_view", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("recent_rank"))
        .filter(pl.col("recent_rank") <= config.recent_pool)
        .select(
            "request_id",
            "user_id",
            "item_id",
            "location_id",
            "recent_rank",
            pl.lit(None, dtype=pl.UInt32).alias("pop_rank"),
        )
    )
    candidates = (
        pl.concat([popular, personal], how="diagonal_relaxed")
        .group_by("request_id", "user_id", "item_id")
        .agg(pl.col("pop_rank").min(), pl.col("recent_rank").min(), pl.col("location_id").first())
        .with_columns(
            (
                1 / (60 + pl.col("pop_rank").fill_null(100_000))
                + 1 / (60 + pl.col("recent_rank").fill_null(100_000))
            ).alias("retrieval_score")
        )
        .sort(["request_id", "retrieval_score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("retrieval_rank"))
        .filter(pl.col("retrieval_rank") <= config.candidate_budget)
    )
    users = past.group_by("user_id").agg(
        pl.len().alias("user_events"),
        pl.col("item_id").n_unique().alias("user_items"),
        (pl.col("event_time_offset_us") // DAY_US).n_unique().alias("user_active_days"),
        ((cutoff - pl.col("event_time_offset_us").max()) / (DAY_US / 24)).alias(
            "user_recency_hours"
        ),
    )
    features = (
        candidates.join(
            queries.drop("event_time_offset_us", "sample_order"),
            on=["request_id", "user_id"],
            how="inner",
        )
        .join(item_stats.drop("microcat_id", "region_id", "location_id"), on="item_id", how="left")
        .join(users, on="user_id", how="left")
        .join(pair_stats, on=["user_id", "item_id"], how="left")
        .join(
            item_stats.select(
                pl.col("item_id").alias("anchor_item_id"),
                pl.col("views_7d").alias("anchor_views_7d"),
            ),
            on="anchor_item_id",
            how="left",
        )
        .join(
            targets.with_columns(pl.lit(1).alias("label")), on=["request_id", "item_id"], how="left"
        )
        .with_columns(
            pl.col(
                "label",
                "views_7d",
                "favorites_7d",
                "messages_7d",
                "views_1d",
                "messages_1d",
                "views_same_phase",
                "anchor_views_7d",
                "pair_views",
                "pair_favorites",
            ).fill_null(0),
            pl.col("pop_rank").fill_null(config.popular_pool + 1),
            pl.col("recent_rank").fill_null(config.recent_pool + 1),
            ((cutoff - pl.col("last_view")) / (DAY_US / 24))
            .fill_null(10_000)
            .alias("pair_recency_hours"),
            (pl.col("location_id") == pl.col("anchor_location_id"))
            .fill_null(False)
            .cast(pl.Int8)
            .alias("same_location"),
            pl.lit(day % 7).alias("week_phase"),
            pl.lit(day).alias("cutoff_day"),
        )
        .with_columns(
            ((pl.col("views_1d") + 1) / (pl.col("views_7d") / 7 + 1)).alias("view_trend"),
            pl.col(CAT_FEATURES).cast(pl.String),
        )
        .select(
            "request_id",
            "user_id",
            "item_id",
            "label",
            "cutoff_day",
            "retrieval_score",
            *FEATURE_SETS["eda"],
        )
        .sort("request_id", "item_id")
    )
    return queries.select("request_id", "user_id", "anchor_item_id"), targets, features


def prepare_all(config: BaselineConfig) -> list[tuple[int, str, Path]]:
    print("Preparing dataset signature and fixed temporal snapshots", flush=True)
    manifest = dataset_manifest(config)
    cache_dir = (
        Path(config.prepared_dir)
        if config.prepared_dir
        else Path(config.output_dir).parent / "baseline-cache" / _cache_key(config, manifest)
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    if config.prepared_dir:
        expected = prepared_contract(config, manifest)
        contract_file = cache_dir / "contract.json"
        if contract_file.exists():
            if json.loads(contract_file.read_text(encoding="utf-8"))["inputs"] != expected:
                raise ValueError(
                    "Prepared snapshots differ from the requested data or query protocol"
                )
        elif any(cache_dir.glob("*/complete.json")):
            raise ValueError("Existing snapshots require a verified corrected-query contract")
        else:
            contract_file.write_text(json.dumps({"inputs": expected}, indent=2), encoding="utf-8")
    schedule = [
        (day, split, cache_dir / str(day))
        for split, days in (
            ("train", config.train_days),
            ("validation", config.validation_days),
            ("test", config.test_days),
        )
        for day in days
    ]
    if all(
        (path / "complete.json").exists()
        and all((path / f"{name}.parquet").exists() for name in ["queries", "targets", "features"])
        for _, _, path in schedule
    ):
        return schedule
    events_path = (
        Path(config.output_dir) / f"user_sample_{config.sample_modulo}_{config.seed}.parquet"
    )
    # This cache is tied to the exact history hash through a sidecar signature.
    signature = events_path.with_suffix(".json")
    if (
        not events_path.exists()
        or not signature.exists()
        or json.loads(signature.read_text()) != manifest
    ):
        pl.scan_parquet(Path(config.data_dir) / "history.parquet").filter(
            pl.col("user_id").hash(seed=config.seed) % config.sample_modulo == 0
        ).collect(engine="streaming").unique().write_parquet(events_path)
        signature.write_text(json.dumps(manifest), encoding="utf-8")
    events = pl.read_parquet(events_path)
    lookup = (
        pl.scan_parquet(Path(config.data_dir) / "catalog.parquet")
        .join(events.select("item_id").unique().lazy(), on="item_id", how="semi")
        .collect(engine="streaming")
    )
    output = []
    for split, days in (
        ("train", config.train_days),
        ("validation", config.validation_days),
        ("test", config.test_days),
    ):
        for day in days:
            directory = cache_dir / str(day)
            if not (
                (directory / "complete.json").exists()
                and all(
                    (directory / f"{name}.parquet").exists()
                    for name in ["queries", "targets", "features"]
                )
            ):
                started = perf_counter()
                print(f"Preparing cutoff day {day} ({split})", flush=True)
                directory.mkdir(exist_ok=True)
                queries, targets, features = prepare_snapshot(events, lookup, config, day)
                for name, frame in (
                    ("queries", queries),
                    ("targets", targets),
                    ("features", features),
                ):
                    frame.write_parquet(directory / f"{name}.parquet")
                info = {
                    "day": day,
                    "queries": queries.height,
                    "targets": targets.height,
                    "rows": features.height,
                    "seconds": perf_counter() - started,
                }
                (directory / "complete.json").write_text(json.dumps(info), encoding="utf-8")
                print(json.dumps(info), flush=True)
            output.append((day, split, directory))
    return output


def prepared_contract(config: BaselineConfig, manifest: dict) -> dict:
    """Versioned data contract independent of model settings and output directories."""
    return {
        "query_unit": "latest-view-per-user-microcategory-region",
        "version": 2,
        "dataset": manifest,
        "parameters": {
            name: getattr(config, name)
            for name in [
                "sample_modulo",
                "max_queries",
                "anchor_hours",
                "candidate_budget",
                "popular_pool",
                "recent_pool",
                "seed",
            ]
        },
    }
