from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

from recsys.baseline_data import CAT_FEATURES, DAY_US, FEATURE_SETS
from recsys.temporal import TemporalConfig


@dataclass(frozen=True)
class ResearchConfig:
    name: str
    protocol_config: str
    classic_config: str
    output_dir: str
    tracking_uri: str
    background_queries_per_day: int
    seed: int
    iterations: int
    depth: int
    learning_rate: float
    threads: int
    rrf_offset: int
    als_min_incremental_recall: float
    learning_curve_sizes: list[int]

    @classmethod
    def load(cls, path: Path) -> ResearchConfig:
        with path.open("rb") as stream:
            return cls(**tomllib.load(stream))


class Data:
    def __init__(self, config: ResearchConfig) -> None:
        self.config = config
        self.protocol = TemporalConfig.load(Path(config.protocol_config))
        self.output = Path(config.output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.raw = Path(self.protocol.data_dir)
        self.prepared = Path(self.protocol.output_dir)
        self.catalog = pl.read_parquet(self.raw / "catalog.parquet")
        self.first_contacts = pl.read_parquet(self.prepared / "first_contacts.parquet")

    def history(self, day: int, users: pl.DataFrame) -> pl.DataFrame:
        frame = (
            pl.scan_parquet(self.raw / "history.parquet")
            .filter(pl.col("event_time_offset_us") <= day * DAY_US)
            .join(users.unique().lazy(), on="user_id", how="semi")
            .collect(engine="streaming")
            .unique()
        )
        if frame["event_time_offset_us"].max() > day * DAY_US:
            raise ValueError("Future event in user history")
        return frame

    def selected(
        self, day: int, *, all_queries: bool = False
    ) -> tuple[pl.DataFrame, pl.DataFrame, int]:
        directory = self.prepared / str(day)
        queries = pl.read_parquet(directory / "queries.parquet")
        targets = pl.read_parquet(directory / "targets.parquet")
        population = queries.height
        if not all_queries:
            positive_ids = targets.select("request_id").unique()
            positives = queries.join(positive_ids, on="request_id", how="semi")
            background = (
                queries.with_columns(
                    pl.col("request_id").hash(seed=self.config.seed).alias("order")
                )
                .sort("order")
                .head(self.config.background_queries_per_day)
                .drop("order")
            )
            queries = pl.concat([positives, background]).unique("request_id")
        return queries, targets, population

    def item_stats(self, day: int) -> pl.DataFrame:
        path = self.output / "item_stats" / f"{day}.parquet"
        if path.exists():
            return pl.read_parquet(path)
        cutoff = day * DAY_US
        history = pl.scan_parquet(self.raw / "history.parquet").filter(
            (pl.col("event_time_offset_us") <= cutoff)
            & (pl.col("event_time_offset_us") > cutoff - 21 * DAY_US)
        )
        first_day = -28
        phase_days = max(1, min(3, (day - first_day) // 7))
        stats = (
            history.group_by("item_id")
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
            .collect(engine="streaming")
        )
        path.parent.mkdir(exist_ok=True)
        stats.write_parquet(path)
        return stats


def pair_stats(events: pl.DataFrame) -> pl.DataFrame:
    return events.group_by("user_id", "item_id").agg(
        (pl.col("event_type") == "view").sum().alias("pair_views"),
        (pl.col("event_type") == "favorite").sum().alias("pair_favorites"),
        pl.col("event_time_offset_us")
        .filter(pl.col("event_type") == "view")
        .max()
        .alias("last_view"),
    )


def fixed_candidates(
    queries: pl.DataFrame,
    catalog: pl.DataFrame,
    stats: pl.DataFrame,
    pairs: pl.DataFrame,
    contacts: pl.DataFrame,
    *,
    limit: int = 100,
) -> pl.DataFrame:
    popular = (
        catalog.join(stats.select("item_id", "views_7d"), on="item_id")
        .filter(pl.col("views_7d") > 0)
        .sort(
            ["microcat_id", "region_id", "views_7d", "item_id"],
            descending=[False, False, True, False],
        )
        .with_columns(
            pl.col("item_id").cum_count().over("microcat_id", "region_id").alias("pop_rank")
        )
        .filter(pl.col("pop_rank") <= 100)
        .join(
            queries.select("request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"),
            on=["microcat_id", "region_id"],
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(contacts, on=["user_id", "item_id"], how="anti")
        .select("request_id", "user_id", "item_id", "pop_rank")
    )
    recent = (
        pairs.filter(pl.col("pair_views") > 0)
        .join(catalog, on="item_id")
        .join(
            queries.select("request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"),
            on=["user_id", "microcat_id", "region_id"],
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(contacts, on=["user_id", "item_id"], how="anti")
        .sort(["request_id", "last_view", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("recent_rank"))
        .filter(pl.col("recent_rank") <= 50)
        .select("request_id", "user_id", "item_id", "recent_rank")
    )
    return (
        pl.concat([popular, recent], how="diagonal_relaxed")
        .group_by("request_id", "user_id", "item_id")
        .agg(pl.col("pop_rank").min(), pl.col("recent_rank").min())
        .with_columns(
            (
                1 / (60 + pl.col("pop_rank").fill_null(100_000))
                + 1 / (60 + pl.col("recent_rank").fill_null(100_000))
            ).alias("score")
        )
        .sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank"))
        .filter(pl.col("rank") <= limit)
    )


def features(
    ranked: pl.DataFrame,
    queries: pl.DataFrame,
    targets: pl.DataFrame,
    stats: pl.DataFrame,
    events: pl.DataFrame,
    catalog: pl.DataFrame,
    day: int,
) -> pl.DataFrame:
    cutoff = day * DAY_US
    pairs = pair_stats(events)
    users = events.group_by("user_id").agg(
        pl.len().alias("user_events"),
        pl.col("item_id").n_unique().alias("user_items"),
        (pl.col("event_time_offset_us") // DAY_US).n_unique().alias("user_active_days"),
        ((cutoff - pl.col("event_time_offset_us").max()) / (DAY_US / 24)).alias(
            "user_recency_hours"
        ),
    )
    fixed_ranks = fixed_candidates(
        queries,
        catalog,
        stats,
        pairs,
        events.filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id")
        .unique(),
        limit=150,
    )
    return (
        ranked.select("request_id", "item_id", pl.col("score").alias("retrieval_score"))
        .join(queries, on="request_id")
        .join(catalog.select("item_id", "location_id"), on="item_id", how="left")
        .join(stats, on="item_id", how="left")
        .join(users, on="user_id", how="left")
        .join(pairs, on=["user_id", "item_id"], how="left")
        .join(
            stats.select(
                pl.col("item_id").alias("anchor_item_id"),
                pl.col("views_7d").alias("anchor_views_7d"),
            ),
            on="anchor_item_id",
            how="left",
        )
        .join(
            fixed_ranks.select("request_id", "item_id", "pop_rank", "recent_rank"),
            on=["request_id", "item_id"],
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
            pl.col("pop_rank").fill_null(101),
            pl.col("recent_rank").fill_null(51),
            ((cutoff - pl.col("last_view")) / (DAY_US / 24))
            .fill_null(10_000)
            .alias("pair_recency_hours"),
            (pl.col("location_id") == pl.col("anchor_location_id"))
            .fill_null(False)
            .cast(pl.Int8)
            .alias("same_location"),
            pl.lit(day % 7).alias("week_phase"),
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


def freeze(config: ResearchConfig, stage: str) -> None:
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    files = [
        Path(__file__),
        Path(__file__).with_name(f"{stage}.py"),
        *sorted(Path("src/recsys/baselines").rglob("*.py")),
        Path("src/recsys/metrics.py"),
        Path("src/recsys/temporal.py"),
    ]
    signature = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()
    protocol = TemporalConfig.load(Path(config.protocol_config))
    protocol_contract = json.loads((Path(protocol.output_dir) / "experiment.json").read_text())
    for name, stats in protocol_contract["input_stats"].items():
        raw = Path(protocol.data_dir) / name
        if raw.stat().st_size != stats["bytes"] or raw.stat().st_mtime_ns != stats["mtime_ns"]:
            raise ValueError("Raw data changed after temporal labels were prepared")
    with Path(config.classic_config).open("rb") as stream:
        classic_config = tomllib.load(stream)
    contract = {
        "config": asdict(config),
        "protocol": protocol_contract,
        "classic_config": classic_config,
        "source_hash": signature,
    }
    path = root / f"experiment_{stage}.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Experiment changed: choose a new output_dir")
    path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    archive = root / "source" / stage
    for source in [
        *files,
        Path(config.protocol_config),
        Path(config.classic_config),
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]:
        target = archive / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
