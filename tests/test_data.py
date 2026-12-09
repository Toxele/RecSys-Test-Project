import polars as pl
import pytest

from recsys.data import REQUIRED_COLUMNS, inspect_dataset


def test_inspect_parquet_without_production_dataset(tmp_path):
    for name, columns in REQUIRED_COLUMNS.items():
        pl.DataFrame({column: [1, 2] for column in columns}).write_parquet(
            tmp_path / f"{name}.parquet"
        )
    summary = inspect_dataset(tmp_path)
    assert set(summary) == set(REQUIRED_COLUMNS)
    assert summary["history"]["rows"] == 2
    assert summary["catalog"]["schema"]["item_id"] == "Int64"


def test_missing_columns_fail_before_tracking(tmp_path):
    pl.DataFrame({"item_id": [1]}).write_parquet(tmp_path / "catalog.parquet")
    with pytest.raises(ValueError, match=r"catalog\.parquet: missing columns"):
        inspect_dataset(tmp_path)
