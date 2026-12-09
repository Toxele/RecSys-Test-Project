import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from mlflow import MlflowClient

from recsys.config import load_config
from recsys.data import inspect_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Parquet inputs and MLflow tracking")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/smoke.toml"))
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    summary = inspect_dataset(config.data_dir)
    if not args.no_tracking:
        uri = os.environ.get("MLFLOW_TRACKING_URI", config.tracking_uri)
        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(config.name)
        experiment_id = (
            experiment.experiment_id if experiment else client.create_experiment(config.name)
        )
        run = client.create_run(experiment_id, tags={"mlflow.runName": config.run_name})
        run_id = run.info.run_id
        try:
            client.log_param(run_id, "data_dir", str(config.data_dir))
            client.log_dict(
                run_id,
                {**asdict(config), "data_dir": str(config.data_dir), "tracking_uri": uri},
                "config.json",
            )
            client.log_artifact(run_id, str(args.config), artifact_path="config")
            client.log_dict(run_id, summary, "dataset_summary.json")
            client.set_tag(run_id, "stage", "bootstrap")
            client.set_terminated(run_id, status="FINISHED")
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        print(f"MLflow run: {run_id}")
    print(json.dumps(summary, indent=2))
