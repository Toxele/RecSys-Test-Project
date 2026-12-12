from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import polars as pl
from mlflow import MlflowClient
from mlflow.entities import Param

from recsys.baseline import paired_interval, rank_predictions
from recsys.baseline_data import BaselineConfig, dataset_manifest, prepare_all
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import RerankConfig, informative, load_splits, neural_data
from recsys.reranking.trees import TreeRanker

METHODS = [
    "catboost_classifier",
    "catboost_ranker",
    "lightgbm_ranker",
    "mlp",
    "transformer",
    "transformer_tversky",
]


def freeze_contract(config: RerankConfig, protocol: BaselineConfig, prepared_key: str) -> Path:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sources = [
        *sorted(Path(__file__).parent.rglob("*.py")),
        *[
            Path(__file__).parents[1] / name
            for name in ("baseline.py", "baseline_data.py", "metrics.py")
        ],
    ]
    signature = hashlib.sha256(b"".join(source.read_bytes() for source in sources)).hexdigest()
    contract = {
        "config": asdict(config),
        "protocol": asdict(protocol),
        "prepared_key": prepared_key,
        "dataset": dataset_manifest(protocol),
        "source_hash": signature,
    }
    path = output / "experiment.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != contract:
        raise ValueError("Data, code, or configuration changed. Choose a new output_dir.")
    path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    archive = output / "source"
    archive.mkdir(exist_ok=True)
    for source in sources:
        relative = source.relative_to(Path(__file__).parents[1])
        target = archive / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    for source in (Path("pyproject.toml"), Path("uv.lock")):
        (archive / source.name).write_bytes(source.read_bytes())
    return archive


def run(config: RerankConfig, methods: list[str], *, prepare_fn: Callable = prepare_all) -> None:
    protocol = BaselineConfig.load(Path(config.protocol_config))
    splits, key = load_splits(protocol, prepare_fn=prepare_fn)
    source = freeze_contract(config, protocol, key)
    output = Path(config.output_dir)
    statistics = []
    for role, part in splits.items():
        labels = part.frame.group_by("request_id").agg(pl.col("label").sum().alias("positives"))
        statistics.append(
            {
                "split": role,
                "queries": part.queries.height,
                "candidate_rows": part.frame.height,
                "positive_candidate_rows": part.frame["label"].sum(),
                "queries_with_positive_candidate": informative(part.frame)["request_id"].n_unique(),
                "max_positive_candidates": labels["positives"].max(),
                "target_queries": part.targets["request_id"].n_unique(),
            }
        )
    pl.DataFrame(statistics).write_csv(output / "data_summary.csv")
    client = MlflowClient(tracking_uri=config.tracking_uri)
    experiment = client.get_experiment_by_name(config.name)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(config.name)
    )
    result_path = output / "comparison.csv"
    records: list[dict[str, Any]] = []
    completed = set()
    if result_path.exists():
        previous = pl.read_csv(result_path)
        records = previous.to_dicts()
        completed = set(previous["method"])
    packed, sizes = None, None
    for method in methods:
        if method in completed:
            print(f"Reusing completed {method}", flush=True)
            continue
        directory = output / method
        directory.mkdir(exist_ok=True)
        active = client.create_run(experiment_id, tags={"mlflow.runName": method})
        run_id = active.info.run_id
        try:
            print(f"Training {method}", flush=True)
            started = perf_counter()
            if method in METHODS[:3]:
                model = TreeRanker(method, config, protocol)
                details = model.fit(splits["train"].frame, directory, key)
                predictor = model.predict
            else:
                from recsys.reranking.neural import predict, train_neural

                if packed is None:
                    # The neural ranking loss uses only groups with both label classes.
                    splits["train"].frame = informative(splits["train"].frame)
                    packed, sizes, preprocessing = neural_data(splits, protocol, config)
                    (output / "preprocessing.json").write_text(
                        json.dumps(preprocessing), encoding="utf-8"
                    )
                assert sizes is not None
                model, device, details = train_neural(
                    method, packed, splits, sizes, config, directory
                )
                predictor = None
            fit_seconds = perf_counter() - started
            (directory / "model_details.json").write_text(json.dumps(details), encoding="utf-8")
            for role in ("validation", "test"):
                part = splits[role]
                before = perf_counter()
                if predictor is not None:
                    scores = predictor(part.frame)
                else:
                    assert packed is not None
                    scores = predict(model, packed[role], config, device)
                seconds = perf_counter() - before
                predictions = rank_predictions(part.frame, scores)
                metrics = query_metrics(part.queries, part.targets, predictions)
                values = summarize_metrics(metrics)
                # Sorting an unchanged candidate set must preserve Recall@100 exactly.
                candidate_metrics = query_metrics(
                    part.queries,
                    part.targets,
                    rank_predictions(part.frame, part.frame["retrieval_score"]),
                )
                if not metrics.select("request_id", "hits_100").equals(
                    candidate_metrics.select("request_id", "hits_100")
                ):
                    raise ValueError("Reranking changed the top-100 candidate membership")
                predictions.write_parquet(directory / f"{role}_predictions.parquet")
                metrics.write_parquet(directory / f"{role}_queries.parquet")
                daily = []
                for day in part.frame["cutoff_day"].unique().sort():
                    ids = (
                        part.frame.filter(pl.col("cutoff_day") == day).select("request_id").unique()
                    )
                    daily.append(
                        {
                            "day": day,
                            **summarize_metrics(metrics.join(ids, on="request_id", how="semi")),
                        }
                    )
                pl.DataFrame(daily).write_csv(directory / f"{role}_daily.csv")
                record = {
                    "method": method,
                    "split": role,
                    **values,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": seconds,
                    "run_id": run_id,
                }
                print(json.dumps(record), flush=True)
                records.append(record)
                for name, value in values.items():
                    client.log_metric(run_id, f"{role}_{name}", value)
            client.log_dict(run_id, asdict(config), "config.json")
            client.log_artifact(run_id, str(output / "experiment.json"))
            client.log_artifact(run_id, str(output / "data_summary.csv"))
            client.log_artifacts(run_id, str(source), artifact_path="source")
            client.log_artifacts(run_id, str(directory), artifact_path="model")
            if predictor is None:
                client.log_artifact(run_id, str(output / "preprocessing.json"))
            client.log_batch(
                run_id,
                params=[
                    Param("method", method),
                    *[Param(name, str(value)) for name, value in details.items()],
                ],
            )
            packages = ["catboost", "lightgbm", "numpy", "polars"]
            if predictor is None:
                packages.append("torch")
            client.log_dict(
                run_id,
                {"python": sys.version, **{name: version(name) for name in packages}},
                "runtime.json",
            )
            client.set_terminated(run_id, status="FINISHED")
            pl.DataFrame(records).write_csv(result_path)
            del model
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
    results = pl.DataFrame(records)
    validation = results.filter(pl.col("split") == "validation").sort(
        config.primary_metric, descending=True
    )
    winner = validation["method"][0]
    (output / "selected.json").write_text(json.dumps({"method": winner}), encoding="utf-8")
    reference = output / "catboost_classifier" / "test_queries.parquet"
    if reference.exists():
        pairs = []
        for method in results["method"].unique():
            metrics_path = output / method / "test_queries.parquet"
            reference_metrics = pl.read_parquet(reference)
            candidate_metrics = pl.read_parquet(metrics_path)
            if config.primary_metric == "ndcg_10_positive":
                reference_metrics = reference_metrics.filter(pl.col("relevant_items") > 0)
                candidate_metrics = candidate_metrics.filter(pl.col("relevant_items") > 0)
            pairs.append(
                {
                    "method": method,
                    **paired_interval(reference_metrics, candidate_metrics, config.seed),
                }
            )
        pl.DataFrame(pairs).write_csv(output / "paired_comparison.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank the same frozen top-100 candidates")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/reranking.toml"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    run(RerankConfig.load(args.config), args.methods)


if __name__ == "__main__":
    main()
