# ruff: noqa: E402
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

np = pytest.importorskip("numpy")

from recsys.baseline_data import DAY_US
from recsys.reranking.data import (
    MISSING_CATEGORY,
    RerankConfig,
    Split,
    Vocabulary,
    informative,
    pack_raw,
    token_values,
)


def test_training_groups_can_have_one_positive_and_exclude_constant_labels():
    frame = pl.DataFrame(
        {"request_id": ["a", "a", "b", "b", "c", "c"], "label": [1, 0, 0, 0, 1, 1]}
    )
    assert informative(frame)["request_id"].to_list() == ["a", "a"]


def test_vocabulary_keeps_negative_ids_and_maps_new_ids_to_unknown():
    vocabulary = Vocabulary(np.array([-12, 0, 42]))
    encoded = vocabulary.encode(np.array([-12, 0, 42, -99, 99]))
    assert encoded.tolist() == [2, 3, 4, 1, 1]


def test_missing_history_metadata_is_unknown_instead_of_an_accidental_numeric_id():
    frame = pl.DataFrame(
        {"item_id": [1], "microcat_id": [7], "region_id": [None], "location_id": [9]}
    )
    values = token_values(frame)
    assert values.dtype == np.int64
    assert values[0, 2] == MISSING_CATEGORY
    vocabulary = Vocabulary(values[:, 2])
    assert vocabulary.encode(values[:, 2]).tolist() == [1]


def test_sequence_inputs_exclude_future_events_and_keep_variable_candidate_count():
    config = replace(
        RerankConfig.load(Path("configs/experiments/reranking.toml")), history_length=2
    )
    frame = pl.DataFrame(
        {
            "request_id": ["q", "q"],
            "user_id": [10, 10],
            "item_id": [2, 3],
            "label": [1, 0],
            "cutoff_day": [-1, -1],
        }
    )
    from recsys.reranking.data import numeric_columns

    frame = frame.with_columns([pl.lit(1).alias(column) for column in numeric_columns(config)])
    queries = pl.DataFrame({"request_id": ["q"], "user_id": [10], "anchor_item_id": [1]})
    catalog = pl.DataFrame(
        {"item_id": [1, 2, 3], "microcat_id": [7] * 3, "region_id": [8] * 3, "location_id": [9] * 3}
    )
    events = pl.DataFrame(
        {
            "user_id": [10, 10],
            "item_id": [1, 999],
            "microcat_id": [7, 7],
            "region_id": [8, 8],
            "location_id": [9, 9],
            "event_type": ["view", "first_text_message"],
            "event_time_offset_us": [-DAY_US - 1, -DAY_US + 1],
        }
    )
    packed = pack_raw(Split(queries, pl.DataFrame(), frame), events, catalog, config, training=True)
    assert packed.arrays["valid"].shape == (1, 2)
    assert packed.arrays["history"][0, 0, 0] == 1
    assert packed.arrays["history_valid"].sum() == 1
    assert 999 not in packed.arrays["history"]
