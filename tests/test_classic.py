# Optional dependencies must be checked before importing the model modules.
# ruff: noqa: E402
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from recsys.baseline_data import DAY_US, BaselineConfig
from recsys.baselines.common import ClassicConfig, complete_ranking, prepare_interactions
from recsys.baselines.covisitation.model import fit_neighbors
from recsys.baselines.implicit_als.model import fit_market, score_user
from recsys.baselines.personalized.model import make_profiles
from recsys.baselines.popularity.model import Popularity


def settings():
    return ClassicConfig.load(Path("configs/experiments/classic.toml"))


def interactions():
    return pl.DataFrame(
        {
            "user_id": [10, 10, 10, 20, 20],
            "item_id": [1, 2, 3, 1, 2],
            "market_id": [0] * 5,
            "day": [-2] * 5,
            "last_us": [-2 * DAY_US + 1] * 5,
            "strength": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )


def test_common_ranking_removes_anchor_contacts_and_duplicate_fallback():
    ids = np.array([1, 2, 3, 4, 5])
    rows = complete_ranking(
        {"request_id": "q", "anchor_item_id": 1},
        np.array([1, 2, 3]),
        np.array([9.0, 8.0, 7.0]),
        ids,
        np.array([5.0, 4.0, 3.0, 2.0, 1.0]),
        {2},
        3,
    )
    assert [row["item_id"] for row in rows] == [3, 4, 5]
    assert [row["rank"] for row in rows] == [1, 2, 3]


def test_covisitation_learns_shared_behavior_and_excludes_seed_itself():
    graph = fit_neighbors(interactions(), np.array([1, 2, 3]), np.array([1]), settings(), -1)
    assert graph[1][0][0] == 2
    assert 1 not in graph[1][0]
    assert np.isfinite(graph[1][1]).all()


def test_popularity_uses_local_and_regional_positive_history():
    catalog = pl.DataFrame({"item_id": [1, 2, 3, 4], "location_id": [10, 10, 20, 10]})
    model = Popularity(catalog, interactions(), -1)
    scores = model.scores(10)
    assert scores[1] > scores[2] > scores[3]


def test_profile_excludes_future_interactions():
    events = pl.DataFrame(
        {
            "user_id": [10, 10],
            "item_id": [1, 999],
            "event_time_offset_us": [-DAY_US - 1, -DAY_US + 1],
            "microcat_id": [7, 7],
            "region_id": [8, 8],
        }
    )
    queries = pl.DataFrame(
        {"request_id": ["q"], "user_id": [10], "market_id": [0], "anchor_item_id": [2]}
    )
    markets = pl.DataFrame({"microcat_id": [7], "region_id": [8], "market_id": [0]})
    profiles = make_profiles(events, queries, markets, -1, settings())
    assert {item for item, _ in profiles["q"]} == {1, 2}


def test_training_data_excludes_future_events(tmp_path):
    config = replace(settings(), output_dir=str(tmp_path / "out"))
    protocol = replace(
        BaselineConfig.load(Path("configs/experiments/baseline.toml")), data_dir=str(tmp_path)
    )
    events = pl.DataFrame(
        {
            "user_id": [10, 10],
            "item_id": [1, 999],
            "event_type": ["view", "view"],
            "event_time_offset_us": [-DAY_US - 1, -DAY_US + 1],
            "microcat_id": [7, 7],
            "region_id": [8, 8],
        }
    )
    events.write_parquet(tmp_path / "history.parquet")
    markets = pl.DataFrame({"microcat_id": [7], "region_id": [8], "market_id": [0]})
    prepared = prepare_interactions(config, protocol, -1, markets, {"test": "fixture"})
    assert prepared["item_id"].to_list() == [1]


def test_als_learns_finite_factors_and_keeps_previously_viewed_items():
    pytest.importorskip("implicit")
    config = replace(settings(), als_factors=2, als_iterations=3)
    users, items, model = fit_market(interactions(), -1, config)
    ids, values = score_user(10, users, items, model, np.array([1, 2, 3]))
    assert set(ids) == {1, 2, 3}
    assert np.isfinite(values).all()
