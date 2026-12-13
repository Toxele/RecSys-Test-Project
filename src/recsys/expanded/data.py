from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from recsys.baseline_data import DAY_US, FEATURE_SETS
from recsys.benchmarks.data import Data, ResearchConfig
from recsys.expanded.config import ExpandedConfig

SOURCE_COLUMNS = [
    "source_fixed_rank",
    "source_personalized_rank",
    "source_covisitation_rank",
    "source_personalized_native",
    "source_covisitation_native",
    "source_implicit_als_rank",
    "source_implicit_als_native",
]
MODEL_COLUMNS = [*FEATURE_SETS["no_week"], "retrieval_score", *SOURCE_COLUMNS]
SELECTOR_COLUMNS = ["retrieval_score", *SOURCE_COLUMNS]


class ExpandedData(Data):
    def __init__(self, config: ExpandedConfig) -> None:
        super().__init__(config.research())
        self.expanded = config
        self.legacy = Path(ResearchConfig.load(Path(config.baseline_config)).output_dir)

    def source_path(self, day: int, method: str) -> Path:
        for root in [self.output, self.legacy]:
            path = root / str(day) / f"{method}.parquet"
            if path.exists() and path.with_suffix(".complete.json").exists():
                return path
        raise FileNotFoundError(f"Missing completed source {method}, day={day}")

    def history(self, day: int, users: pl.DataFrame) -> pl.DataFrame:
        saved = self.legacy / str(day) / "user_history.parquet"
        if not saved.exists():
            return super().history(day, users)
        frame = pl.read_parquet(saved).join(users.unique(), on="user_id", how="semi")
        if frame["event_time_offset_us"].max() > day * DAY_US:
            raise ValueError("Future event in reused user history")
        return frame

    def item_stats(self, day: int) -> pl.DataFrame:
        saved = self.legacy / "item_stats" / f"{day}.parquet"
        return pl.read_parquet(saved) if saved.exists() else super().item_stats(day)

    def verify_query_scope(self, day: int) -> None:
        queries, _, _ = self.selected(day)
        columns = ["request_id", "user_id", "anchor_item_id"]
        saved = pl.read_parquet(self.legacy / str(day) / "scored_queries.parquet")
        if (
            not queries.select(columns)
            .sort("request_id")
            .equals(saved.select(columns).sort("request_id"))
        ):
            raise ValueError("Cached retrieval was generated for different requests")

    def pool_path(self, day: int, family: str) -> Path:
        return self.output / str(day) / f"pool_{family}.parquet"

    def feature_path(self, day: int, family: str) -> Path:
        return self.output / str(day) / f"features_{family}.parquet"

    def source_metadata(self, day: int, method: str) -> dict:
        return json.loads(self.source_path(day, method).with_suffix(".complete.json").read_text())
