"""One fixed directed-view hypothesis, evaluated without opening the historical control."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from recsys.expanded.config import write_json
from recsys.serving.model import Profile, sha256
from recsys.transitions.prepare import prepare_day, prepare_edges
from recsys.transitions.train import run as train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["all", "edges", "day", "train", "report"], default="all"
    )
    parser.add_argument("--day", type=int)
    args = parser.parse_args()
    cfg = tomllib.loads(Path("configs/experiments/transitions.toml").read_text())
    root = Path(cfg["output_dir"])
    root.mkdir(exist_ok=True, parents=True)
    Profile(Path("configs/profiles/quality.toml"))
    paths = [
        *Path("src/recsys/transitions").glob("*.py"),
        Path("configs/experiments/transitions.toml"),
        Path("artifacts/full-als-v1/model/model.json"),
        Path("configs/profiles/quality.toml"),
    ]
    inputs = [
        Path("dataset/public_dataset/history.parquet"),
        Path("dataset/public_dataset/catalog.parquet"),
    ]
    contract = {
        "config": cfg,
        "files": {p.as_posix(): sha256(p) for p in paths},
        "inputs": {
            p.as_posix(): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in inputs
        },
    }
    marker = root / "contract.json"
    if marker.exists() and json.loads(marker.read_text()) != contract:
        raise ValueError("Experiment changed, use a new output directory")
    write_json(marker, contract)
    if args.stage == "all":
        jobs = [
            ("edges", []),
            *[("day", ["--day", str(day)]) for day in cfg["validation_days"] + cfg["train_days"]],
            ("train", []),
            ("report", []),
        ]
        for stage, extra in jobs:
            write_json(root / "progress.json", {"state": "running", "stage": stage, "args": extra})
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-u",
                        "-m",
                        "recsys.transitions.run",
                        "--stage",
                        stage,
                        *extra,
                    ],
                    check=True,
                )
            except Exception as error:
                write_json(
                    root / "progress.json",
                    {"state": "failed", "stage": stage, "args": extra, "error": str(error)},
                )
                raise
        Profile(Path("configs/profiles/quality.toml"))
        write_json(root / "progress.json", {"state": "completed", "control_read": False})
    elif args.stage == "edges":
        prepare_edges(cfg)
    elif args.stage == "day":
        if args.day not in cfg["train_days"] + cfg["validation_days"]:
            raise ValueError("Unregistered day")
        prepare_day(cfg, args.day)
    elif args.stage == "train":
        train(cfg)
    else:
        from recsys.transitions.report import run

        run(cfg)


if __name__ == "__main__":
    main()
