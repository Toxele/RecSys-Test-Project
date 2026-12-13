import json
import zipfile

import pytest
from mlflow import MlflowClient

from recsys.reproducibility.bundle import pack, restore, safe_path
from recsys.reproducibility.tracking import restore as restore_tracking
from recsys.reproducibility.tracking import summary_record, uri


def test_report_bundle_roundtrip_and_conflicts(tmp_path):
    source = tmp_path / "source"
    (source / "notebooks").mkdir(parents=True)
    (source / "artifacts/example").mkdir(parents=True)
    notebook = {"cells": [{"cell_type": "code", "source": ["x = 1\n"]}]}
    (source / "notebooks/example.ipynb").write_text(json.dumps(notebook))
    (source / "artifacts/example/input.json").write_text('{"value": 4}')
    trace = source / "trace.json"
    trace.write_text(
        json.dumps([{"notebook": "example", "inputs": ["artifacts/example/input.json"]}])
    )
    archive = tmp_path / "inputs.zip"
    assert pack(source, archive, trace)["files"] == 1
    target = tmp_path / "target"
    (target / "notebooks").mkdir(parents=True)
    (target / "notebooks/example.ipynb").write_text(json.dumps(notebook))
    assert restore(target, archive)["notebooks"] == 1
    assert restore(target, archive)["files"] == 1
    (target / "artifacts/example/input.json").write_text("changed")
    with pytest.raises(ValueError, match="Existing input differs"):
        restore(target, archive)
    (target / "artifacts/example/input.json").unlink()
    with zipfile.ZipFile(archive, "a") as stream:
        stream.writestr("artifacts/extra.txt", "unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        restore(target, archive)


@pytest.mark.parametrize(
    "name", ["../escape", "artifacts/../escape", "C:/escape", "artifacts/..\\escape"]
)
def test_bundle_rejects_escaping_paths(tmp_path, name):
    with pytest.raises(ValueError):
        safe_path(tmp_path, name)


def test_tracking_import_preserves_metric_history_and_is_idempotent(tmp_path):
    record = summary_record("old-id", "example", "ranker", {"ndcg": 0.17}, {"threads": 2}, 10000)
    record["metrics"].append({"key": "ndcg", "value": 0.18, "timestamp": 11000, "step": 1})
    snapshot = tmp_path / "runs.json"
    snapshot.write_text(json.dumps({"format": 1, "runs": [record]}))
    first = restore_tracking(tmp_path, snapshot)
    assert restore_tracking(tmp_path, snapshot) == first
    client = MlflowClient(tracking_uri=uri(tmp_path / "artifacts/baseline-v1/mlflow.db"))
    points = client.get_metric_history(first["run_ids"]["old-id"], "ndcg")
    assert [(p.value, p.step) for p in points] == [(0.17, 0), (0.18, 1)]
    run = client.get_run(first["run_ids"]["old-id"])
    assert run.data.params["threads"] == "2"
    assert str(tmp_path.resolve().as_uri()) in run.info.artifact_uri
