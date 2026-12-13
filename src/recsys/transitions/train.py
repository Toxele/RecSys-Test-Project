from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMRanker

from recsys.baseline import paired_interval, rank_predictions
from recsys.benchmarks.training import lightgbm_values
from recsys.expanded.config import write_json
from recsys.expanded.resources import measure
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import group_sizes
from recsys.transitions.graph import FEATURES, KEYS


def run(cfg: dict) -> None:
    root = Path(cfg["output_dir"])
    reference = json.loads(Path("artifacts/full-als-v1/model/model.json").read_text())
    train = pl.concat(
        [pl.read_parquet(root / str(day) / "features.parquet") for day in cfg["train_days"]]
    ).sort(*KEYS)
    signature = hashlib.sha256(
        train.select(*KEYS, "label").hash_rows(seed=42).to_numpy().tobytes()
    ).hexdigest()
    if signature != reference["training_row_signature"]:
        raise ValueError("Training keys and labels differ from the frozen full-ALS experiment")
    original = pl.read_parquet("artifacts/full-als-v1/model/validation_metrics.parquet")
    results = []
    for name, additions in [("baseline", []), ("directed_features", FEATURES)]:
        directory = root / "models" / name
        directory.mkdir(exist_ok=True, parents=True)
        if (directory / "result.json").exists():
            results.append(json.loads((directory / "result.json").read_text()))
            continue
        columns = [*reference["columns"], *additions]
        model = LGBMRanker(
            objective="lambdarank", lambdarank_truncation_level=10, **reference["parameters"]
        )
        values = lightgbm_values(train, columns, reference["categories"])
        if not np.isfinite(values).all():
            raise ValueError("Non-finite training matrix")
        with measure(root, "fit_ranker", name=name) as cost:
            model.fit(
                values,
                train["label"].to_numpy(),
                group=group_sizes(train),
                feature_name=columns,
                categorical_feature=[columns.index(c) for c in reference["categories"]],
            )
        model.booster_.save_model(str(directory / "model.txt"))
        del values
        parts = []
        daily = []
        for day in cfg["validation_days"]:
            data = pl.read_parquet(root / str(day) / "features.parquet")
            scores = model.booster_.predict(
                lightgbm_values(data, columns, reference["categories"]), num_threads=2
            )
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite scores")
            ranked = rank_predictions(data, scores)
            q = pl.read_parquet(Path("artifacts/temporal-full-v2") / str(day) / "queries.parquet")
            t = pl.read_parquet(Path("artifacts/temporal-full-v2") / str(day) / "targets.parquet")
            metrics = query_metrics(q, t, ranked)
            if metrics["relevant_items"].sum() != t.height:
                raise ValueError("Target denominator changed")
            ranked.filter(pl.col("rank") <= 10).write_parquet(directory / f"{day}_top10.parquet")
            parts.append(metrics)
            daily.append({"day": day, **summarize_metrics(metrics)})
            del data, ranked, scores
        metrics = pl.concat(parts)
        metrics.write_parquet(directory / "validation_metrics.parquet")
        pl.DataFrame(daily).write_csv(directory / "daily.csv")
        if name == "baseline":
            joined = original.select("request_id", "ndcg_10").join(
                metrics.select("request_id", pl.col("ndcg_10").alias("new")),
                on="request_id",
                validate="1:1",
            )
            if (
                joined.height != original.height
                or joined.select((pl.col("ndcg_10") - pl.col("new")).abs().max()).item() > 1e-12
            ):
                raise ValueError("Baseline did not reproduce frozen per-query NDCG")
        baseline = pl.read_parquet(root / "models/baseline/validation_metrics.parquet")
        result = {
            "name": name,
            **summarize_metrics(metrics),
            **paired_interval(
                baseline.filter(pl.col("relevant_items") > 0),
                metrics.filter(pl.col("relevant_items") > 0),
                42,
            ),
            "fit_seconds": cost["seconds"],
            "train_rows": train.height,
            "positive_rows": int(train["label"].sum()),
            "training_row_signature": signature,
        }
        write_json(directory / "result.json", result)
        write_json(
            directory / "model.json",
            {
                "columns": columns,
                "categories": reference["categories"],
                "parameters": reference["parameters"],
                "train_days": cfg["train_days"],
                "validation_days": cfg["validation_days"],
            },
        )
        pl.DataFrame(
            {"feature": columns, "gain": model.booster_.feature_importance(importance_type="gain")}
        ).write_csv(directory / "importance.csv")
        results.append(result)
        print(json.dumps(result), flush=True)
    write_json(root / "ranking_results.json", results)
