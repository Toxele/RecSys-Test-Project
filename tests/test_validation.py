from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from recsys.baseline_data import DAY_US, BaselineConfig, _cache_key, prepare_snapshot


def test_snapshot_excludes_future_features_contacts_anchor_and_other_regions(tmp_path):
    cutoff = -DAY_US
    hour = DAY_US // 24
    rows = [
        (7, 1, "view", cutoff - hour),
        (7, 2, "view", cutoff - 2 * hour),
        (7, 3, "view", cutoff - 3 * hour),
        (7, 3, "first_text_message", cutoff - 2 * hour),
        (8, 4, "view", cutoff - hour),
        (7, 2, "first_text_message", cutoff + hour),
        (7, 3, "first_text_message", cutoff + hour),
        (7, 6, "first_text_message", cutoff + hour),
        (999, 2, "view", cutoff + hour),
    ]
    events = pl.DataFrame(
        rows, schema=["user_id", "item_id", "event_type", "event_time_offset_us"], orient="row"
    ).with_columns(
        pl.lit(999).alias("microcat_id"),
        pl.lit(999).alias("region_id"),
        pl.lit(999).alias("location_id"),
    )
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 6],
            "microcat_id": [10] * 5,
            "region_id": [20, 20, 20, 21, 20],
            "location_id": [30] * 5,
        }
    )
    events.write_parquet(tmp_path / "history.parquet")
    catalog.write_parquet(tmp_path / "catalog.parquet")
    config = replace(
        BaselineConfig.load(Path("configs/experiments/baseline.toml")), data_dir=str(tmp_path)
    )
    queries, targets, features = prepare_snapshot(events, catalog, config, -1)
    assert queries.filter(pl.col("user_id") == 7).height == 1
    request_id = queries.filter((pl.col("user_id") == 7) & (pl.col("anchor_item_id") == 1))[
        "request_id"
    ][0]
    assert set(targets.filter(pl.col("request_id") == request_id)["item_id"]) == {2, 6}
    candidates = features.filter(pl.col("request_id") == request_id)
    assert set(candidates["item_id"]) == {2}
    assert candidates["views_7d"][0] == 1
    assert candidates["label"][0] == 1
    assert candidates["pair_recency_hours"][0] == 2


def test_prepared_contract_tracks_data_and_sampling_without_model_parameters():
    from recsys.baseline_data import prepared_contract

    config = BaselineConfig.load(Path("configs/experiments/baseline.toml"))
    data = {"sha256": {"history.parquet": "one"}}
    expected = prepared_contract(config, data)
    assert prepared_contract(replace(config, iterations=400, threads=4), data) == expected
    assert prepared_contract(replace(config, max_queries=20), data) != expected
    assert prepared_contract(config, {"sha256": {"history.parquet": "two"}}) != expected
    assert expected["query_unit"] == "latest-view-per-user-microcategory-region"


def test_model_parameters_reuse_prepared_data_but_sampling_changes_it():
    config = BaselineConfig.load(Path("configs/experiments/baseline.toml"))
    manifest = {"sha256": {"history.parquet": "fixed-data"}}
    original = _cache_key(config, manifest)
    changed_model = replace(config, iterations=400, depth=8, learning_rate=0.03, threads=4)
    assert _cache_key(changed_model, manifest) == original
    assert _cache_key(replace(config, sample_modulo=50), manifest) != original


def test_comparison_directory_rejects_mixed_configs_and_prepared_data(tmp_path):
    from recsys.baseline import verify_run_contract

    config = replace(
        BaselineConfig.load(Path("configs/experiments/baseline.toml")), output_dir=str(tmp_path)
    )
    verify_run_contract(config, prepared_key="fixed")
    verify_run_contract(config, prepared_key="fixed")
    with pytest.raises(ValueError, match="another configuration"):
        verify_run_contract(replace(config, iterations=400), prepared_key="fixed")
    with pytest.raises(ValueError, match="Prepared data changed"):
        verify_run_contract(config, prepared_key="different")
