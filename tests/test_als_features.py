import numpy as np
import polars as pl
import pytest

from recsys.als_features.factors import FEATURES, similarities, subset, validate_cache
from recsys.als_features.matched import match


def test_factor_similarity_preserves_pool_and_marks_unknowns():
    q = pl.DataFrame(
        {
            "request_id": ["q"],
            "user_id": [1],
            "anchor_item_id": [10],
            "microcat_id": [2],
            "region_id": [3],
        }
    )
    markets = pl.DataFrame({"market_id": [0], "microcat_id": [2], "region_id": [3]})
    users = pl.DataFrame(
        {
            "market_id": [0],
            "user_id": [1],
            "factor": pl.Series([[2.0, 1.0]], dtype=pl.Array(pl.Float32, 2)),
        }
    )
    items = pl.DataFrame(
        {
            "market_id": [0, 0, 0],
            "item_id": [10, 11, 12],
            "factor": pl.Series(
                [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=pl.Array(pl.Float32, 2)
            ),
        }
    )
    pool = pl.DataFrame({"request_id": ["q"] * 4, "item_id": [10, 11, 12, 99]})
    result = similarities(q, pool, markets, users, items, batch_rows=2).sort("item_id")
    assert result.height == pool.height
    np.testing.assert_allclose(result[FEATURES[0]], [2, 1, 0, 0])
    np.testing.assert_allclose(result[FEATURES[1]], [1, 0, 0, 0])
    assert result[FEATURES[2]].to_list() == [1, 1, 1, 0]
    assert result[FEATURES[3]].to_list() == [1, 1, 0, 0]
    unknown_user = q.with_columns(pl.lit(99).alias("user_id"))
    assert similarities(unknown_user, pool, markets, users, items, 2)[FEATURES[2]].sum() == 0


def test_subset_handles_missing_ids_without_out_of_bounds():
    ids, values = subset(
        np.array([1, 4]), np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([4, 99, -1, 4])
    )
    assert ids.tolist() == [4]
    assert values.tolist() == [[3.0, 4.0]]


def test_match_stays_within_query_band_and_rank_distance():
    positive = pl.DataFrame(
        {
            "request_id": ["q", "other"],
            "item_id": [1, 2],
            "rank_bin": ["01-20"] * 2,
            "retrieval_rank": [5, 5],
            "retrieval_score": [0.1, 0.1],
        }
    )
    negative = pl.DataFrame(
        {
            "request_id": ["q"] * 3,
            "item_id": [10, 11, 12],
            "rank_bin": ["01-20"] * 3,
            "retrieval_rank": [6, 19, 7],
            "retrieval_score": [0.11, 0.1, 0.12],
        }
    )
    matched = match(positive, negative)
    assert matched.height == 1
    assert matched["negative_item_id"].item() == 10


def test_factor_cache_rejects_changed_parameters_matrix_or_future(tmp_path):
    from dataclasses import asdict, replace
    from pathlib import Path

    from recsys.baseline_data import DAY_US
    from recsys.baselines.common import ClassicConfig

    classic = ClassicConfig.load(Path("configs/experiments/classic.toml"))
    matrix = tmp_path / "matrix.parquet"
    matrix.write_bytes(b"dated matrix")
    info = {
        "day": -4,
        "als_parameters": asdict(classic),
        "matrix_path": str(matrix),
        "matrix_bytes": matrix.stat().st_size,
        "matrix_mtime_ns": matrix.stat().st_mtime_ns,
        "dimensions": classic.als_factors,
        "max_input_us": -4 * DAY_US,
    }
    validate_cache(info, -4, classic, matrix)
    with pytest.raises(ValueError, match="als_parameters"):
        validate_cache(info, -4, replace(classic, seed=123), matrix)
    with pytest.raises(ValueError, match="Future"):
        validate_cache({**info, "max_input_us": -4 * DAY_US + 1}, -4, classic, matrix)
    matrix.write_bytes(b"different input matrix")
    with pytest.raises(ValueError, match="matrix_bytes"):
        validate_cache(info, -4, classic, matrix)


def test_paired_signal_weights_queries_and_keeps_user_clusters():
    from recsys.als_features.separation import interval

    rows = pl.DataFrame(
        {
            "request_id": ["a", "a", "a", "b"],
            "user_id": [1, 1, 1, 1],
            "win": [1.0, 1.0, 1.0, 0.0],
        }
    )
    result = interval(rows, "win")
    assert result["query_mean"] == 0.5
    assert result["ci_low"] == 0.5
    assert result["ci_high"] == 0.5
    assert result["users"] == 1


def test_paired_signal_handles_ties_unknowns_and_native_membership():
    from recsys.als_features.separation import paired_values

    pairs = pl.DataFrame({"request_id": ["q"], "positive_item_id": [10], "negative_item_id": [20]})
    values = pl.DataFrame(
        {
            "request_id": ["q", "q"],
            "item_id": [10, 20],
            FEATURES[0]: [2.0, 2.0],
            FEATURES[1]: [0.8, 0.2],
            FEATURES[2]: [1, 1],
            FEATURES[3]: [1, 0],
            "source_implicit_als_native": [0, 0],
        }
    )
    result = paired_values(pairs, values)
    assert result["dot_win"].item() == 0.5
    assert result["dot_known"].item()
    assert not result["cosine_known"].item()
    assert result["native_segment"].item() == "both_outside"
