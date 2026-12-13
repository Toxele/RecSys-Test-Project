import polars as pl
import pytest

from recsys.eda import weighted_ecdf


def test_ecdf_counts_each_user_once_and_combines_equal_values():
    frame = pl.DataFrame({"items": [1, 2, 2, 4], "events": [1, 1, 2, 0]})
    result = weighted_ecdf(frame, "items")
    assert result["value"].to_list() == [1, 2, 4]
    assert result["fraction"].to_list() == pytest.approx([0.25, 0.75, 1])


def test_event_weight_changes_population_and_ignores_zero_weights():
    frame = pl.DataFrame({"items": [1, 2, 2, 4], "events": [1, 1, 2, 0]})
    result = weighted_ecdf(frame, "items", "events")
    assert result["value"].to_list() == [1, 2]
    assert result["fraction"].to_list() == pytest.approx([0.25, 1])


@pytest.mark.parametrize("weights", [[-1, 2], [0, 0], [1, None], [1, float("inf")]])
def test_invalid_ecdf_weights_fail_explicitly(weights):
    with pytest.raises(ValueError):
        weighted_ecdf(
            pl.DataFrame(
                {"items": [1, 2], "events": weights}, schema_overrides={"events": pl.Float64}
            ),
            "items",
            "events",
        )


def test_eda_cache_survives_project_move_and_new_raw_file_timestamps(tmp_path, monkeypatch):
    import os
    import shutil

    from recsys.eda import EdaStudy

    original = tmp_path / "original"
    moved = tmp_path / "moved"
    (original / "src/recsys").mkdir(parents=True)
    (original / "pyproject.toml").write_text("")
    raw = original / "dataset/public_dataset"
    raw.mkdir(parents=True)
    for name in ("catalog", "history", "requests", "requests_extra"):
        pl.DataFrame({"value": [1, 2]}).write_parquet(raw / f"{name}.parquet")
    monkeypatch.chdir(original)
    first = EdaStudy("test")
    expected = first.cached("count", pl.scan_parquet(raw / "history.parquet").select(pl.len()))
    shutil.copytree(original, moved)
    for path in (moved / "dataset/public_dataset").glob("*.parquet"):
        os.utime(path, (1000, 1000))
    monkeypatch.chdir(moved)
    second = EdaStudy("test")

    def forbidden(*args, **kwargs):
        raise AssertionError("Moved project recomputed an existing EDA result")

    monkeypatch.setattr(pl.LazyFrame, "collect", forbidden)
    actual = second.cached(
        "count", pl.scan_parquet(moved / "dataset/public_dataset/history.parquet").select(pl.len())
    )
    assert actual.equals(expected)
    assert second.timings[-1]["cache"] is True
