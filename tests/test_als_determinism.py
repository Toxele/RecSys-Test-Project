from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from recsys.baselines.common import ClassicConfig
from recsys.baselines.implicit_als.model import fit_market


def test_als_factors_are_identical_after_interaction_rows_are_shuffled():
    rng = np.random.default_rng(42)
    users = np.repeat(np.arange(20), 5 * 14)
    items = np.tile(np.repeat(np.arange(5), 14), 20)
    days = np.tile(np.arange(-14, 0), 100)
    data = pl.DataFrame(
        {
            "user_id": users,
            "item_id": items,
            "day": days,
            "strength": rng.integers(1, 10000, len(users)).astype(np.float32),
        }
    )
    cfg = replace(
        ClassicConfig.load(Path("configs/experiments/classic.toml")),
        als_factors=8,
        als_iterations=3,
    )
    u, i, model = fit_market(data, 0, cfg)
    for seed in [11, 23, 37]:
        actual_u, actual_i, actual = fit_market(
            data.sample(fraction=1, shuffle=True, seed=seed), 0, cfg
        )
        np.testing.assert_array_equal(actual_u, u)
        np.testing.assert_array_equal(actual_i, i)
        np.testing.assert_array_equal(actual.user_factors, model.user_factors)
        np.testing.assert_array_equal(actual.item_factors, model.item_factors)
