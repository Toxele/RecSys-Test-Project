from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from time import perf_counter

from recsys.als_features.factors import config
from recsys.expanded.config import write_json


def verify_profiles() -> None:
    for role in ["quality", "efficient"]:
        profile = tomllib.loads(Path(f"configs/profiles/{role}.toml").read_text(encoding="utf-8"))
        if (
            hashlib.sha256(Path(profile["model_path"]).read_bytes()).hexdigest()
            != profile["model_sha256"]
        ):
            raise ValueError(f"Frozen model changed: {role}")


def run() -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    root.mkdir(exist_ok=True, parents=True)
    if cfg["validation_days"] != [-4, -3] or cfg["train_days"] != list(range(-21, -4)):
        raise ValueError("Only the registered training/validation dates are allowed")
    verify_profiles()
    started = perf_counter()
    current = "preflight"
    try:
        # Fail before fitting when any frozen candidate/query/target cache is absent.
        for day in cfg["validation_days"] + cfg["train_days"]:
            for path in [
                Path(cfg["integration_dir"]) / str(day) / "pool_als_1.parquet",
                Path(cfg["integration_dir"]) / str(day) / "lookup_als.parquet",
                Path("artifacts/research-v1") / str(day) / "scored_queries.parquet",
                Path("artifacts/research-v1") / str(day) / "targets.parquet",
            ]:
                if not path.exists():
                    raise FileNotFoundError(path)
        for day in cfg["validation_days"] + cfg["train_days"]:
            current = f"factors and similarities day={day}"
            write_json(root / "progress.json", {"state": "running", "stage": current})
            subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-u",
                    "-m",
                    "recsys.als_features.factors",
                    "--day",
                    str(day),
                ],
                check=True,
            )
        stages = [
            (
                "matched comparisons",
                ["-c", "from recsys.als_features.matched import run; run(True)"],
            ),
            ("paired ALS signal", ["-m", "recsys.als_features.separation"]),
            ("controlled LightGBM ablation", ["-m", "recsys.als_features.train"]),
            ("notebook and coverage report", ["-m", "recsys.als_features.reports"]),
            ("portable review inputs", ["-m", "recsys.review_bundle", "pack", "--include-als"]),
        ]
        for current, args in stages:
            write_json(root / "progress.json", {"state": "running", "stage": current})
            subprocess.run([sys.executable, "-X", "utf8", "-u", *args], check=True)
        verify_profiles()
        write_json(
            root / "complete.json",
            {
                "state": "complete",
                "seconds": perf_counter() - started,
                "control_read": False,
                "working_profiles_changed": False,
                "result": json.loads((root / "model/result.json").read_text(encoding="utf-8")),
            },
        )
        write_json(root / "progress.json", {"state": "complete", "stage": "finished"})
    except Exception as error:
        write_json(
            root / "progress.json", {"state": "failed", "stage": current, "error": str(error)}
        )
        raise


if __name__ == "__main__":
    run()
