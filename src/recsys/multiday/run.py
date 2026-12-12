from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from recsys.als_features.run import verify_profiles
from recsys.expanded.config import write_json
from recsys.multiday.worker import config


def run() -> None:
    cfg = config()
    if cfg["rolling_days"] != [-8, -7] or cfg["validation_days"] != [-4, -3]:
        raise ValueError("Only the registered retrieval cutoffs are allowed")
    root = Path(cfg["output_dir"])
    root.mkdir(exist_ok=True, parents=True)
    verify_profiles()
    files = [
        *Path("src/recsys/multiday").glob("*.py"),
        Path("configs/experiments/multiday.toml"),
        Path("configs/experiments/classic.toml"),
    ]
    contract = {
        "config": cfg,
        "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    marker = root / "contract.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != contract:
        raise ValueError("Retrieval study changed; use a new output directory")
    write_json(marker, contract)
    for path in files:
        destination = root / "source" / path
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, destination)
    started = perf_counter()
    stage = "start"
    try:
        for day in cfg["rolling_days"] + cfg["validation_days"]:
            stage = f"source retrieval day={day}"
            write_json(root / "progress.json", {"state": "running", "stage": stage})
            subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-u",
                    "-m",
                    "recsys.multiday.worker",
                    "--day",
                    str(day),
                ],
                check=True,
            )
        for stage, module in [
            ("coverage and rolling selection", "recsys.multiday.evaluate"),
            ("notebook", "recsys.multiday.report"),
        ]:
            write_json(root / "progress.json", {"state": "running", "stage": stage})
            subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", module], check=True)
        verify_profiles()
        write_json(
            root / "complete.json",
            {
                "phase": "retrieval_only",
                "seconds": perf_counter() - started,
                "control_read": False,
                "ranker_fits": 0,
                "gate": json.loads((root / "retrieval_gate.json").read_text(encoding="utf-8")),
            },
        )
        write_json(root / "progress.json", {"state": "complete", "stage": "retrieval checkpoint"})
    except Exception as error:
        write_json(root / "progress.json", {"state": "failed", "stage": stage, "error": str(error)})
        raise


if __name__ == "__main__":
    run()
