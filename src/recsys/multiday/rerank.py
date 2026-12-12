from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from recsys.als_features.run import verify_profiles
from recsys.expanded.config import write_json
from recsys.multiday.rerank_data import config


def run() -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    root.mkdir(exist_ok=True, parents=True)
    gate = json.loads((Path(cfg["source_dir"]) / "retrieval_gate.json").read_text(encoding="utf-8"))
    if not gate["passes"] or gate["chosen_on_rolling"] != cfg["variant"]:
        raise ValueError("Chosen retrieval source did not pass the registered gate")
    if cfg["train_days"] != list(range(-21, -4)) or cfg["validation_days"] != [-4, -3]:
        raise ValueError("Unexpected main fold")
    if cfg["rolling_train_days"] != list(range(-21, -8)) or cfg["rolling_validation_days"] != [
        -8,
        -7,
    ]:
        raise ValueError("Unexpected early fold")
    verify_profiles()
    files = [
        *Path("src/recsys/multiday").glob("*.py"),
        Path("src/recsys/als_features/factors.py"),
        Path("configs/experiments/multiday_rerank.toml"),
        Path("configs/experiments/classic.toml"),
        Path("configs/experiments/multiday.toml"),
        Path("configs/experiments/temporal.toml"),
    ]
    contract = {
        "config": cfg,
        "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    contract_path = root / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text(encoding="utf-8")) != contract:
        raise ValueError("Reranking study changed; use a new output directory")
    write_json(contract_path, contract)
    for path in files:
        destination = root / "source" / path
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, destination)
    started = perf_counter()
    stage = "start"
    try:
        for day in cfg["train_days"] + cfg["validation_days"]:
            for action in ["prepare", "factors"]:
                stage = f"{action} day={day}"
                write_json(root / "progress.json", {"state": "running", "stage": stage})
                subprocess.run(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-u",
                        "-m",
                        "recsys.multiday.rerank",
                        "--action",
                        action,
                        "--day",
                        str(day),
                    ],
                    check=True,
                )
        for model in [
            "rolling_baseline",
            "rolling_control",
            "rolling_updated",
            "validation_baseline",
            "validation_control",
            "validation_updated",
        ]:
            stage = f"fit {model}"
            write_json(root / "progress.json", {"state": "running", "stage": stage})
            subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-u",
                    "-m",
                    "recsys.multiday.rerank",
                    "--action",
                    "fit",
                    "--model",
                    model,
                ],
                check=True,
            )
        stage = "report"
        write_json(root / "progress.json", {"state": "running", "stage": stage})
        subprocess.run(
            [sys.executable, "-X", "utf8", "-u", "-m", "recsys.multiday.rerank_report"], check=True
        )
        verify_profiles()
        write_json(
            root / "complete.json",
            {
                "control_read": False,
                "working_profiles_changed": False,
                "seconds": perf_counter() - started,
                "fits": 6,
            },
        )
        write_json(root / "progress.json", {"state": "complete", "stage": "finished"})
    except Exception as error:
        write_json(root / "progress.json", {"state": "failed", "stage": stage, "error": str(error)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["prepare", "factors", "fit"])
    parser.add_argument("--day", type=int)
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.action is None:
        run()
    elif args.action == "prepare":
        from recsys.multiday.rerank_data import prepare

        prepare(args.day)
    elif args.action == "factors":
        from recsys.multiday.rerank_data import prepare_factors

        prepare_factors(args.day)
    else:
        from recsys.multiday.rerank_train import run as fit

        fit(args.model)


if __name__ == "__main__":
    main()
