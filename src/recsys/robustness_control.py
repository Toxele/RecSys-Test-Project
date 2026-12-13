"""One fixed comparison on the previously inspected final control dates."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import polars as pl

from recsys.als_features.factors import prepare, prepare_features
from recsys.baseline import paired_interval, rank_predictions
from recsys.benchmarks.data import Data as ResearchData
from recsys.benchmarks.data import ResearchConfig
from recsys.benchmarks.training import lightgbm_values
from recsys.expanded.config import write_json
from recsys.integration.data import Data, load_config
from recsys.memory.run import prepare as prepare_memory
from recsys.metrics import query_metrics, summarize_metrics
from recsys.robustness import CONFIG, KEYS


def run() -> None:
    cfg = tomllib.loads(CONFIG.read_text())
    root = Path(cfg["output_dir"]) / "control"
    models = {name: Path(cfg[f"{name}_model"]) for name in ["reference", "candidate"]}
    days = [-2, -1]
    files = [
        CONFIG,
        Path(__file__),
        Path("configs/experiments/classic.toml"),
        Path("configs/experiments/integration.toml"),
        Path("configs/experiments/memory_ranker.toml"),
        Path("src/recsys/als_features/factors.py"),
        Path("src/recsys/integration/data.py"),
        Path("src/recsys/memory/run.py"),
        *[
            directory / name
            for directory in models.values()
            for name in ["model.txt", "model.json"]
        ],
    ]
    signature = {
        "days": days,
        "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "status": "control dates previously inspected in earlier research",
        "policy": "fixed trained models, no control-based tuning",
    }
    contract = root / "contract.json"
    if contract.exists() and json.loads(contract.read_text()) != signature:
        raise ValueError("Control comparison changed. Use a new directory.")
    write_json(contract, signature)
    if (root / "result.json").exists():
        return
    memory_cfg = tomllib.loads(Path("configs/experiments/memory_ranker.toml").read_text())
    memory_cfg["output_dir"] = str(root / "memory")
    integration_cfg = load_config()
    integration_cfg["output_dir"] = str(root / "integration")
    integration_cfg["memory_ranker_dir"] = memory_cfg["output_dir"]
    data = Data(integration_cfg)
    research = ResearchData(ResearchConfig.load(Path(memory_cfg["research_config"])))
    factor_cfg = {
        "output_dir": str(root / "factors"),
        "integration_dir": integration_cfg["output_dir"],
        "candidate_limit": 300,
        "batch_rows": 100000,
        "score_check_atol": 0.0001,
        "score_check_rtol": 0.001,
    }
    parts = {name: [] for name in models}
    for day in days:
        write_json(root / "progress.json", {"state": "preparing", "day": day})
        prepare_memory(research, memory_cfg, Path(memory_cfg["output_dir"]), day)
        data.prepare(day, "als")
        prepare(factor_cfg, day)
        prepare_features(factor_cfg, day)
        frame = data.frame(day, {"family": "als", "memory": True, "limit": 300})
        expected = frame.height
        frame = frame.join(
            pl.read_parquet(root / "factors" / str(day) / "features.parquet"),
            on=KEYS,
            validate="1:1",
        )
        if frame.height != expected:
            raise ValueError("Missing control factor features")
        temporal = Path("artifacts/temporal-full-v2") / str(day)
        q = pl.read_parquet(temporal / "queries.parquet")
        t = pl.read_parquet(temporal / "targets.parquet")
        for name, folder in models.items():
            directory = root / name
            directory.mkdir(exist_ok=True, parents=True)
            metadata = json.loads((folder / "model.json").read_text())
            model = lgb.Booster(model_file=str(folder / "model.txt"))
            values = lightgbm_values(frame, metadata["columns"], metadata["categories"])
            scores = model.predict(values, num_threads=2)
            if not np.isfinite(scores).all():
                raise ValueError("Invalid control predictions")
            ranked = rank_predictions(frame, scores)
            metrics = query_metrics(q, t, ranked)
            if metrics["relevant_items"].sum() != t.height:
                raise ValueError("Control target denominator changed")
            metrics.write_parquet(directory / f"{day}_metrics.parquet")
            ranked.filter(pl.col("rank") <= 10).write_parquet(directory / f"{day}_top10.parquet")
            parts[name].append(metrics)
        print(f"Control evaluated day={day}", flush=True)
    complete = {name: pl.concat(rows) for name, rows in parts.items()}
    result = {name: summarize_metrics(rows) for name, rows in complete.items()}
    result["paired"] = paired_interval(
        *[complete[n].filter(pl.col("relevant_items") > 0) for n in models], cfg["seed"]
    )
    write_json(root / "result.json", result)
    write_json(root / "progress.json", {"state": "completed", "days": days})


if __name__ == "__main__":
    run()
