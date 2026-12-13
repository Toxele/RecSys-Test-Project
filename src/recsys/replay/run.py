"""Detached, checkpointed historical baseline replay and faithful notebook rendering."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import polars as pl
import psutil

from recsys.baseline_data import (
    CAT_FEATURES,
    FEATURE_SETS,
    BaselineConfig,
    prepare_all,
)
from recsys.baselines.common import ClassicConfig
from recsys.expanded.config import write_json
from recsys.replay.data import prepare
from recsys.reranking.data import RerankConfig

ROOT = Path("artifacts/baseline-replay-v1")


def stage(name: str) -> None:
    write_json(ROOT / "progress.json", {"state": "running", "stage": name})
    print(name, flush=True)


def audit(protocol: BaselineConfig) -> None:
    """Existing queries must retain their candidates and input feature values."""
    original = BaselineConfig.load(Path("configs/experiments/baseline.toml"))
    old = {day: path for day, _, path in prepare_all(original)}
    checks = []
    columns = ["label", "retrieval_score", *FEATURE_SETS["eda"]]
    for day, _, path in prepare(protocol):
        fresh = pl.read_parquet(path / "features.parquet")
        previous = pl.read_parquet(old[day] / "features.parquet")
        shared = (
            fresh.select("request_id")
            .unique()
            .join(previous.select("request_id").unique(), on="request_id", how="inner")
        )
        a = fresh.join(shared, on="request_id", how="semi").sort("request_id", "item_id")
        b = previous.join(shared, on="request_id", how="semi").sort("request_id", "item_id")
        if not a.select("request_id", "item_id").equals(b.select("request_id", "item_id")):
            raise ValueError(f"Candidate algorithm changed on shared queries, day={day}")
        for column in columns:
            if column in CAT_FEATURES:
                if not a[column].equals(b[column]):
                    raise ValueError(f"Categorical feature changed: {column}")
            elif not np.allclose(a[column].to_numpy(), b[column].to_numpy(), atol=1e-6, rtol=1e-6):
                raise ValueError(f"Numerical feature or label changed: day={day}, column={column}")
        checks.append({"day": day, "shared_queries": shared.height, "shared_candidates": a.height})
    write_json(ROOT / "input_equivalence.json", {"passed": True, "checks": checks})


def run() -> None:
    ROOT.mkdir(exist_ok=True, parents=True)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    stage("waiting for current multiday study")
    while True:
        current = json.loads(Path("artifacts/multiday-rerank-v1/progress.json").read_text())
        if current["state"] in ["complete", "completed"]:
            break
        if current["state"] == "failed":
            raise RuntimeError("The preceding study failed, replay training was not started")
        time.sleep(10)
    if psutil.virtual_memory().available < 4 * 1024**3:
        raise MemoryError("Less than 4 GiB free before baseline replay")
    protocol = BaselineConfig.load(Path("configs/experiments/baseline_replay.toml"))
    classic = ClassicConfig.load(Path("configs/experiments/classic_replay.toml"))
    rerank = RerankConfig.load(Path("configs/experiments/reranking_replay.toml"))
    original = BaselineConfig.load(Path("configs/experiments/baseline.toml"))
    assert {k: v for k, v in asdict(original).items() if k not in ["name", "output_dir"]} == {
        k: v for k, v in asdict(protocol).items() if k not in ["name", "output_dir"]
    }
    files = [
        *Path("src/recsys/replay").glob("*.py"),
        *Path("src/recsys/reranking").glob("*.py"),
        *Path("src/recsys/baselines").rglob("*.py"),
        Path("src/recsys/baseline_data.py"),
        Path("src/recsys/benchmarks/data.py"),
        Path("src/recsys/metrics.py"),
        *[
            Path(f"configs/experiments/{name}_replay.toml")
            for name in ["baseline", "classic", "reranking"]
        ],
    ]
    contract = {
        "protocol": asdict(protocol),
        "classic": asdict(classic),
        "rerank": asdict(rerank),
        "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "intent": "same cohort, cutoffs, candidate budget and models, corrected query unit",
        "control_role": "historical replay, previously inspected dates, not a new holdout",
    }
    registered = ROOT / "contract.json"
    if registered.exists() and json.loads(registered.read_text()) != contract:
        raise ValueError("Replay contract changed")
    write_json(registered, contract)
    for path in files:
        target = ROOT / "source" / path
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)
    templates = ROOT / "templates"
    templates.mkdir(exist_ok=True)
    for name in ["01_classic_comparison", "02_reranking_comparison"]:
        target = templates / f"{name}.ipynb"
        if not target.exists():
            shutil.copyfile(Path("notebooks/baselines") / target.name, target)
    stage("preparing corrected original-cohort snapshots")
    prepare(protocol)
    stage("checking candidate and feature equivalence")
    audit(protocol)
    stage("training all four classical methods")
    from recsys.baselines.run import METHODS as classic_methods
    from recsys.baselines.run import run as train_classic

    train_classic(classic, classic_methods, prepare_fn=prepare)
    stage("training all six rerankers")
    import torch

    from recsys.reranking.run import METHODS as rerank_methods
    from recsys.reranking.run import run as train_rerank

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.35)

    train_rerank(rerank, rerank_methods, prepare_fn=prepare)
    stage("executing faithful draft notebooks")
    from recsys.replay.report import render

    render()
    write_json(
        ROOT / "progress.json", {"state": "completed", "stage": "all models and notebooks complete"}
    )


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        write_json(ROOT / "progress.json", {"state": "failed", "error": str(error)})
        raise
