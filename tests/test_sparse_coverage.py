import numpy as np
import polars as pl

from recsys.als_features.factors import FEATURES
from recsys.representations.sparse import graph_paths, score_status, shared_users


def test_sorted_audience_intersection_handles_empty_and_signed_ids():
    assert shared_users(np.array([-5, 1, 7]), np.array([-5, 0, 1, 8])).tolist() == [-5, 1]
    assert len(shared_users(np.array([], dtype=int), np.array([1]))) == 0


def test_graph_paths_exclude_self_user_and_target_seed_and_deduplicate_bridges():
    targets = pl.DataFrame({"request_id": ["q"], "item_id": [50], "user_id": [1], "market_id": [0]})
    edges = pl.DataFrame(
        {"market_id": [0] * 6, "item_id": [50, 50, 10, 20, 20, 21], "user_id": [1, 2, 1, 2, 3, 2]}
    )
    seeds = pl.DataFrame({"request_id": ["q"] * 4, "item_id": [50, 10, 20, 21]})
    result = graph_paths(targets, seeds, edges)
    assert result["matrix_users"].item() == 2
    assert result["bridge_users"].item() == 1
    assert result["linked_seeds"].item() == 2
    assert graph_paths(targets, seeds.head(2), edges)["bridge_users"].item() == 0


def test_factor_support_and_factor_persistence_are_different():
    frame = pl.DataFrame(
        {
            "matrix_users": [0, 3, 3, 3, 3, 3],
            "user_in_matrix": [True, False, True, True, True, True],
            FEATURES[2]: [0, 0, 0, 1, 1, 1],
            "native_count": [100] * 6,
            "gap_to_native100": [None, None, None, -0.1, 0.0, 0.1],
        }
    )
    assert frame.with_columns(score_status())["score_status"].to_list() == [
        "no_item_in_matrix",
        "no_user_in_matrix",
        "factor_not_persisted",
        "below_top100_boundary",
        "near_top100_boundary",
        "above_boundary_audit",
    ]
