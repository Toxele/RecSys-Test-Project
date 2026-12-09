from pathlib import Path

import pytest

from recsys.config import load_config


def test_relative_dataset_path_uses_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "experiment.toml"
    path.write_text(
        'name = "test"\nrun_name = "smoke"\ndata_dir = "dataset"\n'
        'tracking_uri = "http://127.0.0.1:5001"\n',
        encoding="utf-8",
    )
    assert load_config(path).data_dir == tmp_path / "dataset"


@pytest.mark.parametrize("value", ['""', '"   "', "123"])
def test_invalid_config_values_are_rejected(tmp_path, value):
    path = tmp_path / "experiment.toml"
    path.write_text(
        f'name = {value}\nrun_name = "smoke"\ndata_dir = "dataset"\n'
        'tracking_uri = "http://127.0.0.1:5001"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty strings"):
        load_config(path)


def test_shipped_config_loads():
    assert load_config(Path("configs/experiments/smoke.toml")).name == "recsys-bootstrap"
