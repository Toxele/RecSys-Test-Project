from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from recsys.baseline_data import DAY_US
from recsys.baselines.common import ClassicConfig
from recsys.baselines.covisitation.model import fit_neighbors
from recsys.multiday.graph import fit, windows


def interactions():
    return pl.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2],
            "item_id": [10, 20, 30, 10, 20],
            "day": [-4, -3, -1, -4, -1],
            "last_us": [
                -4 * DAY_US + 1,
                -3 * DAY_US + 1,
                -DAY_US + 1,
                -4 * DAY_US + 2,
                -DAY_US + 2,
            ],
        }
    )


def test_daily_graph_matches_original_scores_and_neighbors():
    cfg = replace(ClassicConfig.load(Path("configs/experiments/classic.toml")), neighbor_limit=10)
    data = interactions()
    ids = np.array([10, 20, 30, 99])
    old = fit_neighbors(data, ids, ids, cfg, 0)
    new = fit(windows(data, 1), ids, ids, cfg, 0)
    assert old.keys() == new.keys()
    for key in old:
        np.testing.assert_array_equal(old[key][0], new[key][0])
        np.testing.assert_allclose(old[key][1], new[key][1], rtol=0, atol=0)


def test_windows_cross_midnight_without_disjoint_bucket_boundaries():
    result = windows(interactions(), 3)
    # User 1's active day -3 includes both -4 and -3; active day -1 includes -3 and -1.
    assert set(result.filter((pl.col("user_id") == 1) & (pl.col("day") == -3))["item_id"]) == {
        10,
        20,
    }
    assert set(result.filter((pl.col("user_id") == 1) & (pl.col("day") == -1))["item_id"]) == {
        20,
        30,
    }
    assert result.filter(pl.col("day") == -2).height == 0
    assert result.select("user_id", "item_id", "day").unique().height == result.height


def test_graph_rejects_future_events_and_bad_window():
    cfg = ClassicConfig.load(Path("configs/experiments/classic.toml"))
    with pytest.raises(ValueError, match="Future"):
        fit(
            interactions().with_columns(pl.lit(1).alias("last_us")),
            np.array([10]),
            np.array([10]),
            cfg,
            0,
        )
    with pytest.raises(ValueError, match="widths"):
        windows(interactions(), 0)


def test_fusion_preserves_budget_and_does_not_duplicate_votes_inside_source():
    from recsys.multiday.evaluate import add_source

    base = pl.DataFrame(
        {"request_id": ["q"] * 3, "item_id": [10, 20, 30], "score": [0.04, 0.03, 0.02]}
    )
    source = pl.DataFrame({"request_id": ["q"], "item_id": [30], "rank": [1]})
    pool = add_source(base, source, 60, 2)
    assert pool["item_id"].to_list() == [10, 30]
    assert pool["rank"].to_list() == [1, 2]
    with pytest.raises(ValueError, match="Duplicated"):
        add_source(base, pl.concat([source, source]), 60, 2)


def test_multiday_decay_keeps_finite_scores_and_eligible_candidates():
    cfg = ClassicConfig.load(Path("configs/experiments/classic.toml"))
    graph = fit(windows(interactions(), 7), np.array([10, 20]), np.array([10]), cfg, 0, 3.0)
    assert set(graph[10][0]).issubset({20})
    assert np.isfinite(graph[10][1]).all()


def test_rolling_category_mappings_encode_values_and_unknowns():
    from recsys.benchmarks.training import lightgbm_values
    from recsys.multiday.rerank_train import category_mappings

    train = pl.DataFrame({"microcat_id": ["20", "3", "20"], "views": [1.0, 2.0, 3.0]})
    mappings = category_mappings(train, ["microcat_id"])
    values = lightgbm_values(train, ["microcat_id", "views"], mappings)
    np.testing.assert_array_equal(values[:, 0], [0, 1, 0])
    unknown = lightgbm_values(
        pl.DataFrame({"microcat_id": ["new"], "views": [0.0]}), ["microcat_id", "views"], mappings
    )
    assert unknown[0, 0] == -1


def test_cosine_drift_guard_distinguishes_near_zero_norms():
    from recsys.multiday.rerank_data import well_conditioned_cosine

    assert not well_conditioned_cosine(6.8e-12, 6.9e-12, 0.65, 0.65)
    assert not well_conditioned_cosine(6.5e-5, 6.5e-5, 0.65, 0.65)
    assert well_conditioned_cosine(0.2, 0.2, 0.65, 0.65)
    assert well_conditioned_cosine(0.2, 1e-12, 0.65, 0.65)
