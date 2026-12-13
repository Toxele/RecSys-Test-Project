from pathlib import Path

import polars as pl
import pytest

from recsys.baseline_data import DAY_US
from recsys.temporal import (
    TemporalConfig,
    anchor_events,
    evaluate,
    filter_contacts,
    first_contacts,
    make_queries,
    make_targets,
)


def settings():
    return TemporalConfig.load(Path("configs/experiments/temporal.toml"))


def test_target_windows_are_separate_and_an_adjacent_split_is_valid(tmp_path):
    config = settings()
    assert max(config.train_days) + 1 == min(config.validation_days)
    # Validate through the public loader, using a minimal modified TOML.
    source = Path("configs/experiments/temporal.toml").read_text()
    path = tmp_path / "bad.toml"
    path.write_text(source.replace("validation_days = [-4, -3]", "validation_days = [-5, -4]"))
    with pytest.raises(ValueError, match="overlap"):
        TemporalConfig.load(path)


def test_anchor_generation_uses_last_six_hours_and_handles_cutoff_boundaries():
    cutoff = -DAY_US
    frame = pl.DataFrame(
        {
            "user_id": [1] * 4,
            "item_id": [10, 11, 12, 13],
            "event_type": ["view"] * 4,
            "event_time_offset_us": [cutoff, cutoff - DAY_US // 4, cutoff - 1, cutoff + 1],
        }
    )
    views = anchor_events(frame.lazy(), settings(), cutoffs=[-1]).collect()
    assert set(views["item_id"]) == {10, 11, 12}


def test_query_is_latest_anchor_per_user_market_with_a_deterministic_tie_break():
    catalog = pl.DataFrame(
        {
            "item_id": [10, 20, 30, 40],
            "microcat_id": [1] * 4,
            "region_id": [2, 2, 3, 2],
            "location_id": [4] * 4,
        }
    )
    views = pl.DataFrame(
        {"user_id": [1] * 4, "item_id": [10, 20, 30, 40], "event_time_offset_us": [-4, -2, -1, -2]}
    )
    queries = make_queries(views, catalog, -1)
    assert set(queries["anchor_item_id"]) == {20, 30}
    assert queries.select("user_id", "microcat_id", "region_id").unique().height == queries.height


def test_first_contact_is_per_item_and_prior_contact_filter_keeps_views():
    cutoff = -DAY_US
    history = pl.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 1],
            "item_id": [10, 10, 20, 20, 30],
            "event_type": ["view", "first_text_message", "view", "first_text_message", "view"],
            "event_time_offset_us": [cutoff - 3, cutoff - 2, cutoff - 1, cutoff + 1, cutoff - 1],
        }
    )
    contacts = first_contacts(history.lazy()).collect()
    assert contacts.height == 2
    candidates = pl.DataFrame({"user_id": [1, 1, 1], "item_id": [10, 20, 30]})
    allowed = filter_contacts(candidates, contacts, -1)
    assert set(allowed["item_id"]) == {20, 30}


def test_targets_exclude_anchor_past_contacts_other_markets_and_late_contacts():
    cutoff = -DAY_US
    catalog = pl.DataFrame(
        {
            "item_id": [10, 20, 30, 40, 50],
            "microcat_id": [1] * 5,
            "region_id": [2, 2, 2, 3, 2],
            "location_id": [4] * 5,
        }
    )
    views = pl.DataFrame({"user_id": [1], "item_id": [10], "event_time_offset_us": [cutoff - 1]})
    queries = make_queries(views, catalog, -1)
    contacts = pl.DataFrame(
        {
            "user_id": [1] * 5,
            "item_id": [10, 20, 30, 40, 50],
            "first_contact_us": [cutoff + 1, cutoff + 2, cutoff, cutoff + 3, cutoff + DAY_US + 1],
        }
    ).join(catalog, on="item_id")
    assert make_targets(queries, contacts, -1)["item_id"].to_list() == [20]


def test_positive_query_ndcg_counts_missing_candidates_and_reports_empty_queries():
    queries = pl.DataFrame({"request_id": ["a", "b", "empty"], "user_id": [1, 2, 3]})
    targets = pl.DataFrame({"request_id": ["a", "b"], "item_id": [10, 20]})
    ranked = pl.DataFrame({"request_id": ["a", "b"], "item_id": [10, 99], "rank": [1, 1]})
    values = evaluate(queries, targets, ranked)
    assert values["ndcg_10_positive"] == 0.5
    assert values["ndcg_10"] == pytest.approx(1 / 3)
    assert values["target_query_share"] == pytest.approx(2 / 3)
