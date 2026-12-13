"""Portable MLflow metric history using public MLflow APIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, ViewType

from recsys.releases import sha256


def uri(database: Path) -> str:
    return f"sqlite:///{database.resolve().as_posix()}"


def export(root: Path, destination: Path) -> None:
    client = MlflowClient(tracking_uri=uri(root / "artifacts/baseline-v1/mlflow.db"))
    experiments = client.search_experiments(view_type=ViewType.ALL, max_results=1000)
    records = []
    for experiment in experiments:
        runs = client.search_runs(
            [experiment.experiment_id], run_view_type=ViewType.ALL, max_results=10000
        )
        for run in runs:
            history = [
                {"key": key, "value": point.value, "timestamp": point.timestamp, "step": point.step}
                for key in sorted(run.data.metrics)
                for point in client.get_metric_history(run.info.run_id, key)
                if math.isfinite(point.value)
            ]
            records.append(
                {
                    "source_id": run.info.run_id,
                    "experiment": experiment.name,
                    "start_time": run.info.start_time,
                    "end_time": run.info.end_time,
                    "status": run.info.status,
                    "lifecycle_stage": run.info.lifecycle_stage,
                    "params": run.data.params,
                    "tags": run.data.tags,
                    "metrics": history,
                }
            )
    release = json.loads((root / "models/quality/release.json").read_text(encoding="utf-8"))
    validation = json.loads((root / "models/quality/validation.json").read_text(encoding="utf-8"))
    meta = json.loads((root / "models/quality/model.json").read_text(encoding="utf-8"))
    final = {
        **validation["ranking"],
        **{f"retrieval_{k}": v for k, v in validation["retrieval"].items()},
        "fit_seconds": meta["cost"]["seconds"],
    }
    records.append(
        summary_record(
            "release:quality",
            "submission-release",
            "quality",
            final,
            {
                "model_sha256": release["files"]["model.txt"],
                "features": len(meta["columns"]),
                "candidate_limit": 300,
            },
            int((root / "models/quality/validation.json").stat().st_mtime * 1000),
        )
    )
    for path in sorted((root / "artifacts/directed-transitions-v1/models").glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        records.append(
            summary_record(
                f"file:{path.relative_to(root).as_posix()}",
                "directed-transitions-v1",
                path.parent.name,
                result,
                {"window_days": 7, "session_minutes": 30, "minimum_users": 2},
                int(path.stat().st_mtime * 1000),
            )
        )
    snapshot = {
        "format": 1,
        "scope": "metrics, parameters and metric histories; model artifacts are separate",
        "experiments": sorted({r["experiment"] for r in records}),
        "runs": sorted(records, key=lambda r: (r["experiment"], r["source_id"])),
    }
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(records)} runs to {destination}", flush=True)


def summary_record(
    source_id: str, experiment: str, name: str, result: dict, params: dict, timestamp: int
) -> dict:
    return {
        "source_id": source_id,
        "experiment": experiment,
        "start_time": timestamp,
        "end_time": timestamp,
        "status": "FINISHED",
        "lifecycle_stage": "active",
        "params": {k: str(v) for k, v in params.items()},
        "tags": {
            "mlflow.runName": name,
            "record_type": "saved_result_summary",
            "timestamp_scope": "saved result file modification time, not training start",
        },
        "metrics": [
            {"key": k, "value": v, "timestamp": timestamp, "step": 0}
            for k, v in result.items()
            if isinstance(v, (int, float)) and math.isfinite(v)
        ],
    }


def restore(root: Path, snapshot: Path) -> dict:
    data = json.loads(snapshot.read_text(encoding="utf-8"))
    if data["format"] != 1:
        raise ValueError("Unsupported tracking snapshot")
    directory = root / "artifacts/baseline-v1"
    directory.mkdir(exist_ok=True, parents=True)
    marker = directory / "imported_snapshot.json"
    database = directory / "mlflow.db"
    checksum = sha256(snapshot)
    if marker.exists() and database.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous["snapshot_sha256"] == checksum:
            return previous
    client = MlflowClient(tracking_uri=uri(database))
    experiment_ids = [e.experiment_id for e in client.search_experiments(view_type=ViewType.ALL)]
    existing = client.search_runs(experiment_ids, run_view_type=ViewType.ALL, max_results=10000)
    known = {r.data.tags.get("snapshot_source_id", r.info.run_id): r.info.run_id for r in existing}
    mapping = {}
    for record in data["runs"]:
        source_id = record["source_id"]
        if source_id in known:
            mapping[source_id] = known[source_id]
            continue
        experiment = client.get_experiment_by_name(record["experiment"])
        eid = (
            experiment.experiment_id
            if experiment
            else client.create_experiment(
                record["experiment"],
                artifact_location=(
                    root / "mlruns" / hashlib.sha256(record["experiment"].encode()).hexdigest()[:16]
                )
                .resolve()
                .as_uri(),
            )
        )
        tags = {**record["tags"], "snapshot_source_id": source_id, "imported_from_snapshot": "true"}
        run = client.create_run(eid, start_time=record["start_time"], tags=tags)
        run_id = run.info.run_id
        params = [Param(k, str(v)) for k, v in record["params"].items()]
        for start in range(0, len(params), 100):
            client.log_batch(run_id, params=params[start : start + 100])
        metrics = [
            Metric(p["key"], p["value"], p["timestamp"], p["step"]) for p in record["metrics"]
        ]
        for start in range(0, len(metrics), 1000):
            client.log_batch(run_id, metrics=metrics[start : start + 1000])
        client.set_terminated(run_id, status=record["status"], end_time=record["end_time"])
        if record["lifecycle_stage"] == "deleted":
            client.delete_run(run_id)
        mapping[source_id] = run_id
    result = {"snapshot_sha256": checksum, "runs": len(mapping), "run_ids": mapping}
    marker.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "restore", "ui"])
    parser.add_argument("--file", type=Path, default=Path("reports/tracking/runs.json"))
    parser.add_argument("--port", type=int, default=5002)
    args = parser.parse_args()
    root = Path.cwd()
    if args.action == "export":
        export(root, args.file)
        return
    result = restore(root, args.file)
    print(f"Tracking history ready: {result['runs']} runs", flush=True)
    if args.action == "ui":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mlflow",
                "ui",
                "--backend-store-uri",
                uri(root / "artifacts/baseline-v1/mlflow.db"),
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
