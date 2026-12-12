from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import polars as pl
from numpy.typing import NDArray

from recsys.baseline_data import DAY_US, BaselineConfig


@dataclass(frozen=True)
class ClassicConfig:
    name: str
    protocol_config: str
    output_dir: str
    tracking_uri: str
    fit_days: int
    top_k: int
    basket_cap: int
    neighbor_limit: int
    seed_batch: int
    profile_items: int
    anchor_weight: float
    similarity_shrinkage: float
    half_life_days: float
    favorite_weight: float
    message_weight: float
    als_factors: int
    als_iterations: int
    als_regularization: float
    als_alpha: float
    threads: int
    seed: int

    @classmethod
    def load(cls, path: Path) -> ClassicConfig:
        with path.open("rb") as source:
            config = cls(**tomllib.load(source))
        if config.top_k != 100 or min(config.fit_days, config.basket_cap, config.profile_items) < 1:
            raise ValueError("Expected top_k=100 and positive history settings")
        return config


def prepare_interactions(
    config: ClassicConfig,
    protocol: BaselineConfig,
    day: int,
    markets: pl.DataFrame,
    dataset: dict[str, Any],
) -> pl.DataFrame:
    payload = {
        "dataset": dataset,
        "days": config.fit_days,
        "favorite": config.favorite_weight,
        "message": config.message_weight,
        "markets": markets.sort("market_id").to_dicts(),
        "implementation": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(config.output_dir).parent / "classic-cache" / key / f"{day}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    cutoff = day * DAY_US
    strength = (
        pl.when(pl.col("event_type") == "view")
        .then(1.0)
        .when(pl.col("event_type") == "favorite")
        .then(config.favorite_weight)
        .when(pl.col("event_type") == "first_text_message")
        .then(config.message_weight)
        .otherwise(0.0)
    )
    frame = (
        pl.scan_parquet(Path(protocol.data_dir) / "history.parquet")
        .filter(
            (pl.col("event_time_offset_us") > cutoff - config.fit_days * DAY_US)
            & (pl.col("event_time_offset_us") <= cutoff)
        )
        .join(markets.lazy(), on=["microcat_id", "region_id"], how="inner")
        .with_columns((pl.col("event_time_offset_us") // DAY_US).cast(pl.Int16).alias("day"))
        .group_by("user_id", "item_id", "market_id", "day")
        .agg(
            pl.col("event_time_offset_us").max().alias("last_us"),
            strength.sum().cast(pl.Float32).alias("strength"),
        )
        .collect(engine="streaming")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame.write_parquet(temporary)
    temporary.replace(path)
    return frame


def top_indices(item_ids: NDArray, scores: NDArray, limit: int, excluded: set[int]) -> NDArray:
    import numpy as np

    if limit <= 0:
        return np.array([], dtype=np.int64)
    valid = np.isfinite(scores)
    if excluded:
        valid &= ~np.isin(item_ids, np.fromiter(excluded, dtype=item_ids.dtype))
    indices = np.flatnonzero(valid)
    if len(indices) > limit:
        values = scores[indices]
        threshold = np.partition(values, len(values) - limit)[len(values) - limit]
        indices = indices[values >= threshold]
    order = np.lexsort((item_ids[indices], -scores[indices]))
    return indices[order[:limit]]


def complete_ranking(
    request: dict[str, Any],
    primary_ids: NDArray,
    primary_scores: NDArray,
    fallback_ids: NDArray,
    fallback_scores: NDArray,
    contacts: set[int],
    limit: int,
) -> list[dict[str, Any]]:
    excluded = contacts | {int(request["anchor_item_id"])}
    rows = []
    for source, ids, scores in (
        ("model", primary_ids, primary_scores),
        ("fallback", fallback_ids, fallback_scores),
    ):
        for index in top_indices(ids, scores, limit - len(rows), excluded):
            item = int(ids[index])
            rows.append(
                {
                    "request_id": request["request_id"],
                    "item_id": item,
                    "rank": len(rows) + 1,
                    "score": float(scores[index]),
                    "source": source,
                }
            )
            excluded.add(item)
        if len(rows) == limit:
            break
    return rows


def assert_eligible(
    predictions: pl.DataFrame,
    queries: pl.DataFrame,
    catalog: pl.DataFrame,
    contacts: pl.DataFrame,
) -> None:
    if predictions.unique(subset=["request_id", "item_id"]).height != predictions.height:
        raise ValueError("Duplicate recommendation")
    checked = predictions.join(queries, on="request_id").join(
        catalog.select("item_id", "market_id"), on="item_id", how="left", suffix="_item"
    )
    if checked.filter(
        (pl.col("item_id") == pl.col("anchor_item_id"))
        | pl.col("market_id_item").is_null()
        | (pl.col("market_id_item") != pl.col("market_id"))
    ).height:
        raise ValueError("Ineligible anchor, category, region, or catalog membership")
    if checked.join(contacts, on=["user_id", "item_id"], how="inner").height:
        raise ValueError("Previously contacted item recommended")


def ensure_config(config: ClassicConfig) -> None:
    path = Path(config.output_dir) / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    values = asdict(config)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != values:
        raise ValueError("Use a new output_dir for a different configuration")
    path.write_text(json.dumps(values, indent=2), encoding="utf-8")
