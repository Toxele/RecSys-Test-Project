from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from recsys.baseline_data import CAT_FEATURES, DAY_US, FEATURE_SETS, BaselineConfig, prepare_all

TOKEN_COLUMNS = ["item_id", "microcat_id", "region_id", "location_id"]
MISSING_CATEGORY = -(2**63)


def token_values(frame: pl.DataFrame) -> NDArray:
    return frame.select(pl.col(TOKEN_COLUMNS).cast(pl.Int64).fill_null(MISSING_CATEGORY)).to_numpy()


@dataclass(frozen=True)
class RerankConfig:
    name: str
    protocol_config: str
    output_dir: str
    tracking_uri: str
    feature_set: str
    history_length: int
    history_days: int
    embedding_dim: int
    heads: int
    layers: int
    dropout: float
    id_dropout: float
    epochs: int
    patience: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    tversky_alpha: float
    tversky_beta: float
    tversky_weight: float
    threads: int
    seed: int
    primary_metric: str = "ndcg_10"

    @classmethod
    def load(cls, path: Path) -> RerankConfig:
        with path.open("rb") as stream:
            config = cls(**tomllib.load(stream))
        if config.embedding_dim % config.heads or config.history_length < 1:
            raise ValueError("Invalid attention dimensions or history length")
        return config


@dataclass
class Split:
    queries: pl.DataFrame
    targets: pl.DataFrame
    frame: pl.DataFrame


def load_splits(
    protocol: BaselineConfig, *, prepare_fn: Callable = prepare_all
) -> tuple[dict[str, Split], str]:
    prepared = prepare_fn(protocol)
    result = {}
    for role in ("train", "validation", "test"):
        parts = [path for _, split, path in prepared if split == role]
        queries, targets, frame = (
            pl.concat([pl.read_parquet(path / f"{name}.parquet") for path in parts])
            for name in ("queries", "targets", "features")
        )
        frame = frame.sort("request_id", "item_id")
        result[role] = Split(queries, targets, frame)
    return result, prepared[0][2].parent.name


def informative(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(
        (pl.col("label").sum().over("request_id") > 0)
        & (pl.col("label").sum().over("request_id") < pl.len().over("request_id"))
    )


def group_sizes(frame: pl.DataFrame) -> NDArray:
    """Frame must be ordered by request_id, as all model inputs are."""
    return frame.group_by("request_id", maintain_order=True).len()["len"].to_numpy()


def numeric_columns(config: RerankConfig) -> list[str]:
    return [column for column in FEATURE_SETS[config.feature_set] if column not in CAT_FEATURES]


def numeric_values(frame: pl.DataFrame, columns: list[str]) -> NDArray:
    values = frame.select(pl.col(columns).cast(pl.Float32)).to_numpy()
    return np.log1p(np.maximum(values, 0)).astype(np.float32)


class Vocabulary:
    """0 is padding, 1 is unknown. Values are fitted on training inputs only."""

    def __init__(self, values: NDArray) -> None:
        self.values = np.unique(values)
        self.values = self.values[self.values != MISSING_CATEGORY]

    def encode(self, values: NDArray) -> NDArray:
        if not len(self.values):
            return np.ones(values.shape, dtype=np.int64)
        positions = np.searchsorted(self.values, values)
        safe = np.minimum(positions, len(self.values) - 1)
        known = (positions < len(self.values)) & (self.values[safe] == values)
        return np.where(known, positions + 2, 1).astype(np.int64)

    def __len__(self) -> int:
        return len(self.values) + 2


@dataclass
class Packed:
    frame: pl.DataFrame
    arrays: dict[str, NDArray]
    row_query: NDArray
    row_slot: NDArray

    def scores(self, matrix: NDArray) -> NDArray:
        return matrix[self.row_query, self.row_slot]


def pack_raw(
    split: Split,
    events: pl.DataFrame,
    catalog: pl.DataFrame,
    config: RerankConfig,
    *,
    training: bool,
) -> Packed:
    frame = informative(split.frame) if training else split.frame
    requests = (
        frame.select("request_id", "user_id", "cutoff_day")
        .unique()
        .sort("request_id")
        .join(split.queries.select("request_id", "anchor_item_id"), on="request_id")
        .sort("request_id")
        .with_row_index("query_index")
    )
    mapping = requests.select("request_id", "query_index")
    row_query = frame.join(mapping, on="request_id", maintain_order="left")[
        "query_index"
    ].to_numpy()
    row_slot = frame.select((pl.col("item_id").cum_count().over("request_id") - 1).alias("slot"))[
        "slot"
    ].to_numpy()
    count = requests.height
    capacity = int(group_sizes(frame).max())
    arrays = {
        "numeric": np.zeros((count, capacity, len(numeric_columns(config))), dtype=np.float32),
        "candidate": np.zeros((count, capacity, 4), dtype=np.int64),
        "valid": np.zeros((count, capacity), dtype=np.bool_),
        "labels": np.zeros((count, capacity), dtype=np.float32),
        "anchor": np.zeros((count, 4), dtype=np.int64),
        "history": np.zeros((count, config.history_length, 4), dtype=np.int64),
        "event": np.zeros((count, config.history_length), dtype=np.int64),
        "age": np.zeros((count, config.history_length, 1), dtype=np.float32),
        "history_valid": np.zeros((count, config.history_length), dtype=np.bool_),
    }
    candidates = frame.select("item_id").join(catalog, on="item_id", maintain_order="left")
    if candidates.null_count().sum_horizontal().item():
        raise ValueError("Candidate absent from current catalog")
    arrays["candidate"][row_query, row_slot] = token_values(candidates)
    arrays["numeric"][row_query, row_slot] = numeric_values(frame, numeric_columns(config))
    arrays["labels"][row_query, row_slot] = frame["label"].to_numpy()
    arrays["valid"][row_query, row_slot] = True
    anchors = requests.select(pl.col("anchor_item_id").alias("item_id")).join(
        catalog, on="item_id", maintain_order="left"
    )
    arrays["anchor"][:] = token_values(anchors)
    for day in requests["cutoff_day"].unique().sort():
        cutoff = day * DAY_US
        active = requests.filter(pl.col("cutoff_day") == day)
        history = (
            events.filter(
                (pl.col("event_time_offset_us") <= cutoff)
                & (pl.col("event_time_offset_us") > cutoff - config.history_days * DAY_US)
            )
            .join(active.select("user_id").unique(), on="user_id", how="semi")
            .sort("user_id", "event_time_offset_us", "item_id", "event_type")
            .group_by("user_id", maintain_order=True)
            .tail(config.history_length)
            .join(active.select("user_id", "query_index"), on="user_id", how="inner")
            .sort("query_index", "event_time_offset_us", "item_id", "event_type")
            .with_columns((pl.col("item_id").cum_count().over("query_index") - 1).alias("slot"))
        )
        q, slot = history["query_index"].to_numpy(), history["slot"].to_numpy()
        arrays["history"][q, slot] = token_values(history)
        arrays["event"][q, slot] = (
            history["event_type"].replace_strict(
                {"view": 1, "favorite": 2, "first_text_message": 3}
            )
        ).to_numpy()
        arrays["age"][q, slot, 0] = np.log1p(
            (cutoff - history["event_time_offset_us"].to_numpy()) / (DAY_US / 24)
        )
        arrays["history_valid"][q, slot] = True
    return Packed(frame, arrays, row_query, row_slot)


def neural_data(
    splits: dict[str, Split], protocol: BaselineConfig, config: RerankConfig
) -> tuple[dict[str, Packed], list[int], dict[str, Any]]:
    items = pl.concat(
        [part.frame.select("item_id") for part in splits.values()]
        + [
            part.queries.select(pl.col("anchor_item_id").alias("item_id"))
            for part in splits.values()
        ]
    ).unique()
    catalog = (
        pl.scan_parquet(Path(protocol.data_dir) / "catalog.parquet")
        .join(items.lazy(), on="item_id", how="semi")
        .select(TOKEN_COLUMNS)
        .collect(engine="streaming")
    )
    sample_name = f"user_sample_{protocol.sample_modulo}_{protocol.seed}.parquet"
    events_path = Path(protocol.output_dir) / sample_name
    if not events_path.exists() and protocol.prepared_dir:
        events_path = Path(protocol.prepared_dir).parent / sample_name
    events = pl.read_parquet(events_path)
    packed = {}
    for role, part in splits.items():
        print(f"Packing {role} histories", flush=True)
        packed[role] = pack_raw(part, events, catalog, config, training=role == "train")
    train = packed["train"].arrays
    valid_values = train["numeric"][train["valid"]]
    mean = valid_values.mean(axis=0)
    scale = np.maximum(valid_values.std(axis=0), 0.1)
    vocabularies = []
    for column in range(4):
        values = np.concatenate(
            [
                train["candidate"][:, :, column][train["valid"]],
                train["anchor"][:, column],
                train["history"][:, :, column][train["history_valid"]],
            ]
        )
        vocabularies.append(Vocabulary(values))
    for part in packed.values():
        arrays = part.arrays
        arrays["numeric"] = np.clip((arrays["numeric"] - mean) / scale, -8, 8)
        for field in ("candidate", "anchor", "history"):
            for column, vocabulary in enumerate(vocabularies):
                arrays[field][..., column] = vocabulary.encode(arrays[field][..., column])
        arrays["candidate"][~arrays["valid"]] = 0
        arrays["history"][~arrays["history_valid"]] = 0
    preprocessing = {
        "numeric_columns": numeric_columns(config),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "vocabularies": [vocabulary.values.tolist() for vocabulary in vocabularies],
    }
    return packed, [len(vocabulary) for vocabulary in vocabularies], preprocessing
