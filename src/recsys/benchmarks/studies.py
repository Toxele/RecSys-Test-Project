from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import polars as pl
from mlflow import MlflowClient

from recsys.baseline import paired_interval, rank_predictions
from recsys.baseline_data import FEATURE_SETS
from recsys.baselines.common import ClassicConfig
from recsys.benchmarks.data import Data, ResearchConfig, freeze
from recsys.benchmarks.diagnostics import native_unions
from recsys.benchmarks.diagnostics import run as diagnose
from recsys.benchmarks.fusion import materialize
from recsys.benchmarks.retrieval import SOURCES, predict_day, unions
from recsys.benchmarks.source_features import run as source_signals
from recsys.benchmarks.training import (
    cat_pool,
    fit_model,
    prepare_day,
    run_models,
    train_frame,
)
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import informative


def fixed_plan(data: Data) -> list[dict]:
    result = [
        {"name": f"classifier_{feature}", "kind": "classifier", "features": feature}
        for feature in ["base", "intent", "no_week", "eda"]
    ]
    result.extend(
        [
            {"name": "ranker_no_week", "kind": "ranker", "features": "no_week"},
            {"name": "lightgbm_no_week", "kind": "lightgbm", "features": "no_week"},
        ]
    )
    for count, hard in [(20, False), (20, True), (50, True)]:
        result.append(
            {
                "name": f"ranker_neg_{count}_{'hard' if hard else 'random'}",
                "kind": "ranker",
                "features": "no_week",
                "negative_count": count,
                "hard": hard,
            }
        )
    groups = informative(train_frame(data, "fixed"))["request_id"].n_unique()
    result.extend(
        {
            "name": f"ranker_curve_{size}_neg20",
            "kind": "ranker",
            "features": "no_week",
            "groups": size,
            "negative_count": 20,
            "hard": False,
        }
        for size in data.config.learning_curve_sizes
        if size < groups
    )
    result.append(
        {
            "name": "classifier_balanced",
            "kind": "classifier",
            "features": "no_week",
            "balanced": True,
        }
    )
    result.extend(
        {
            "name": f"classifier_neg_{count}_{'hard' if hard else 'random'}",
            "kind": "classifier",
            "features": "no_week",
            "negative_count": count,
            "hard": hard,
        }
        for count, hard in [(20, False), (20, True), (50, True)]
    )
    return result


def prepare_pool(data: Data, pool: str) -> None:
    if pool != "fixed":
        methods = SOURCES if "all" in pool or pool == "implicit_als" else SOURCES[:-1]
        classic = replace(
            ClassicConfig.load(Path(data.config.classic_config)), output_dir=data.config.output_dir
        )
        for day in data.protocol.train_days:
            print(f"Preparing selected retrieval={pool}, day={day}", flush=True)
            predict_day(data, classic, day, methods)
            unions(data.output / str(day), data.config.rrf_offset)
            native_unions(data, day)
            if pool.startswith("weighted_"):
                materialize(data, day)
    for day, _ in data.protocol.schedule():
        prepare_day(data, day, pool)


def rolling(data: Data, pool: str) -> None:
    frame = train_frame(data, pool)
    records = []
    for name, days in [("early", [-10, -9]), ("middle", [-7, -6])]:
        path = data.output / "rolling" / f"{pool}_{name}"
        path.mkdir(parents=True, exist_ok=True)
        if (path / "summary.csv").exists():
            records.extend(pl.read_csv(path / "summary.csv").to_dicts())
            continue
        # A training query at d uses labels through d+1; they must end by validation T.
        train = frame.filter(pl.col("cutoff_day") + 1 <= min(days))
        specification = {"kind": "classifier", "features": "no_week"}
        start = perf_counter()
        model, details = fit_model(train, data.config, specification, path)
        fit_seconds = perf_counter() - start
        fold_records = []
        for day in days:
            evaluation = pl.read_parquet(data.output / str(day) / f"features_{pool}.parquet")
            scores = model.predict(
                cat_pool(evaluation, FEATURE_SETS["no_week"], grouped=False),
                prediction_type="RawFormulaVal",
            )
            q = pl.read_parquet(data.prepared / str(day) / "queries.parquet")
            t = pl.read_parquet(data.prepared / str(day) / "targets.parquet")
            metrics = query_metrics(q, t, rank_predictions(evaluation, scores))
            metrics.write_parquet(path / f"{day}_metrics.parquet")
            fold_records.append(
                {
                    "fold": name,
                    "pool": pool,
                    "day": day,
                    "last_training_cutoff": int(train["cutoff_day"].max()),
                    **summarize_metrics(metrics),
                    "fit_seconds": fit_seconds,
                    "train_groups": details["train_groups"],
                }
            )
        pl.DataFrame(fold_records).write_csv(path / "summary.csv")
        records.extend(fold_records)
        del model
    pl.DataFrame(records).write_csv(data.output / f"rolling_{pool}.csv")


def finalize(data: Data) -> None:
    rows = pl.read_csv(data.output / "ranking_comparison.csv")
    summary = rows.group_by("name", "pool", "split").agg(
        pl.col("queries", "queries_with_targets").sum(),
        ((pl.col("ndcg_10") * pl.col("queries")).sum() / pl.col("queries").sum()).alias("ndcg_10"),
        *[
            (
                (pl.col(metric) * pl.col("queries_with_targets")).sum()
                / pl.col("queries_with_targets").sum()
            ).alias(metric)
            for metric in ["ndcg_10_positive", "recall_100_positive"]
        ],
        pl.col("fit_seconds").first(),
        pl.col("predict_seconds").sum(),
    )
    summary.write_csv(data.output / "ranking_summary.csv")
    selected = (
        summary.filter(pl.col("split") == "validation")
        .sort("ndcg_10_positive", descending=True)
        .row(0, named=True)
    )
    (data.output / "selected_model.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )
    reference = pl.read_parquet(
        data.output / "models/fixed_classifier_no_week/test_metrics.parquet"
    ).filter(pl.col("relevant_items") > 0)
    pairs = []
    for name in rows["name"].unique():
        evaluated = pl.read_parquet(data.output / "models" / name / "test_metrics.parquet").filter(
            pl.col("relevant_items") > 0
        )
        pairs.append({"name": name, **paired_interval(reference, evaluated, data.config.seed)})
    pl.DataFrame(pairs).write_csv(data.output / "paired_positive_ndcg.csv")
    client = MlflowClient(tracking_uri=data.config.tracking_uri)
    for run_id in rows["run_id"].unique():
        for file in [
            "ranking_summary.csv",
            "paired_positive_ndcg.csv",
            "selected_model.json",
            "selected_retrieval.json",
            "retrieval_summary.csv",
        ]:
            client.log_artifact(run_id, str(data.output / file))
        client.log_artifacts(run_id, str(data.output / "source/training"), artifact_path="source")
        client.log_artifacts(
            run_id,
            str(data.output / "source/study_dependencies"),
            artifact_path="study_dependencies",
        )
        for file in ["dependency_contract.json", "model_plan.json", "experiment_studies.json"]:
            client.log_artifact(run_id, str(data.output / file))
    print(summary, flush=True)
    print("Selected by validation:", json.dumps(selected), flush=True)


def run(config: ResearchConfig) -> None:
    dependency_files = [
        path for path in Path(__file__).parent.glob("*.py") if path.name != "performance.py"
    ]
    dependency_files.extend(
        Path(path)
        for path in [
            "src/recsys/baseline.py",
            "src/recsys/baseline_data.py",
            "src/recsys/reranking/data.py",
            "configs/experiments/research.toml",
        ]
    )
    dependencies = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in dependency_files
    }
    dependency_path = Path(config.output_dir) / "dependency_contract.json"
    if dependency_path.exists() and json.loads(dependency_path.read_text()) != dependencies:
        raise ValueError("Benchmark helper code changed: choose a new output directory")
    dependency_path.write_text(json.dumps(dependencies, indent=2), encoding="utf-8")
    for path in dependency_files:
        snapshot = Path(config.output_dir) / "source/study_dependencies" / path
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(path.read_bytes())
    # Validate both producer contracts before reusing data or running a model.
    freeze(config, "retrieval")
    freeze(config, "training")
    freeze(config, "studies")
    diagnose(config)
    data = Data(config)
    prepare_pool(data, "fixed")
    planned = fixed_plan(data)
    (data.output / "model_plan.json").write_text(json.dumps(planned, indent=2), encoding="utf-8")
    run_models(data, "fixed", planned)
    rolling(data, "fixed")
    selected_pool = json.loads((data.output / "selected_retrieval.json").read_text())["selected"][
        "method"
    ]
    if selected_pool != "fixed":
        prepare_pool(data, selected_pool)
        run_models(
            data,
            selected_pool,
            [
                {"name": "classifier_no_week", "kind": "classifier", "features": "no_week"},
                {"name": "ranker_no_week", "kind": "ranker", "features": "no_week"},
                {"name": "lightgbm_no_week", "kind": "lightgbm", "features": "no_week"},
            ],
        )
        rolling(data, selected_pool)
        source_signals(data, selected_pool)
    finalize(data)


if __name__ == "__main__":
    run(ResearchConfig.load(Path("configs/experiments/research.toml")))
