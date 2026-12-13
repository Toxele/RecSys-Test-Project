from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import polars as pl
from lightgbm import Booster, LGBMClassifier, LGBMRanker
from mlflow import MlflowClient
from mlflow.entities import Param

from recsys.baseline import rank_predictions
from recsys.baseline_data import CAT_FEATURES
from recsys.benchmarks.training import lightgbm_values, sample_negatives
from recsys.expanded.config import write_json
from recsys.expanded.data import MODEL_COLUMNS, SELECTOR_COLUMNS, ExpandedData
from recsys.expanded.pools import coverage, prepare_features
from recsys.expanded.resources import measure
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import group_sizes


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    limit: int
    days: list[int]
    selector: bool = False
    feature_tag: str | None = None


def sample_training(
    frame: pl.DataFrame,
    count: int,
    seed: int,
    *,
    selector: bool,
    background: pl.DataFrame | None = None,
) -> pl.DataFrame:
    groups = frame.group_by("request_id").agg(
        pl.col("label").sum().alias("positives"), pl.len().alias("rows")
    )
    if selector:
        keep = groups.filter(pl.col("positives") > 0).select("request_id")
        if background is not None:
            keep = pl.concat([keep, background.select("request_id")]).unique()
    else:
        keep = groups.filter(
            (pl.col("positives") > 0) & (pl.col("positives") < pl.col("rows"))
        ).select("request_id")
    return sample_negatives(frame.join(keep, on="request_id", how="semi"), count, seed, hard=False)


def baseline_features(data: ExpandedData, day: int) -> Path:
    path = data.feature_path(day, "baseline")
    if path.exists() and path.with_suffix(".complete.json").exists():
        return path
    directory = data.legacy / str(day)
    frame = (
        pl.read_parquet(directory / "features_weighted_p2_f1_sources.parquet")
        .join(
            pl.read_parquet(directory / "weighted_p2_f1.parquet").select(
                "request_id", "item_id", pl.col("rank").alias("candidate_rank")
            ),
            on=["request_id", "item_id"],
        )
        .with_columns(
            pl.lit(101).alias("source_implicit_als_rank"),
            pl.lit(0).alias("source_implicit_als_native"),
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame.write_parquet(temporary)
    temporary.replace(path)
    write_json(path.with_suffix(".complete.json"), {"rows": frame.height})
    return path


def feature_file(data: ExpandedData, day: int, spec: ModelSpec) -> Path:
    if spec.family == "baseline":
        return baseline_features(data, day)
    if spec.feature_tag:
        path = data.feature_path(day, spec.feature_tag)
        if not path.with_suffix(".complete.json").exists():
            raise ValueError(f"Incomplete selected feature cache {path}")
        return path
    return prepare_features(data, day, spec.family)


def light_frame(data: ExpandedData, day: int, family: str) -> pl.DataFrame:
    from recsys.expanded.pools import prepare_pool

    queries, targets, _ = data.selected(day)
    return (
        pl.read_parquet(prepare_pool(data, day, family))
        .select(
            "request_id",
            "item_id",
            pl.col("score").alias("retrieval_score"),
            pl.col("rank").alias("candidate_rank"),
            *SELECTOR_COLUMNS[1:],
        )
        .join(queries.select("request_id", "user_id"), on="request_id")
        .join(
            targets.with_columns(pl.lit(1).alias("label")), on=["request_id", "item_id"], how="left"
        )
        .with_columns(pl.col("label").fill_null(0))
    )


def training_data(data: ExpandedData, spec: ModelSpec) -> tuple[pl.DataFrame, list[dict]]:
    parts, rows = [], []
    for day in spec.days:
        frame = (
            light_frame(data, day, spec.family)
            if spec.selector
            else pl.read_parquet(feature_file(data, day, spec))
        ).filter(pl.col("candidate_rank") <= spec.limit)
        # selected() contains all target queries; recover the original population hash sample.
        background = (
            pl.scan_parquet(data.prepared / str(day) / "queries.parquet")
            .with_columns(pl.col("request_id").hash(seed=data.config.seed).alias("order"))
            .sort("order")
            .head(data.config.background_queries_per_day)
            .select("request_id")
            .collect()
        )
        sampled = sample_training(
            frame,
            data.expanded.negative_count,
            data.config.seed,
            selector=spec.selector,
            background=background,
        )
        columns = SELECTOR_COLUMNS if spec.selector else MODEL_COLUMNS
        parts.append(sampled.select("request_id", "item_id", "label", *columns))
        positive_groups = frame.filter(pl.col("label") > 0)["request_id"].n_unique()
        rows.append(
            {
                "day": day,
                "candidate_rows": frame.height,
                "positive_groups": positive_groups,
                "positive_rows": int(frame["label"].sum()),
                "sampled_rows": sampled.height,
                "sampled_groups": sampled["request_id"].n_unique(),
                "sampled_positive_rows": int(sampled["label"].sum()),
            }
        )
    return pl.concat(parts).sort("request_id", "item_id"), rows


def client(data: ExpandedData) -> MlflowClient:
    return MlflowClient(tracking_uri=data.config.tracking_uri)


def fit(data: ExpandedData, spec: ModelSpec) -> tuple[Booster, dict[str, Any]]:
    directory = data.output / "models" / spec.name
    metadata_path = directory / "model.json"
    if metadata_path.exists() and (directory / "model.txt").exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["specification"] != asdict(spec):
            raise ValueError("Saved model has a different specification")
        return Booster(model_file=str(directory / "model.txt")), metadata
    directory.mkdir(parents=True, exist_ok=True)
    tracking = client(data)
    experiment = tracking.get_experiment_by_name(data.config.name)
    experiment_id = (
        experiment.experiment_id if experiment else tracking.create_experiment(data.config.name)
    )
    run = tracking.create_run(experiment_id, tags={"mlflow.runName": spec.name})
    try:
        with measure(data.output, "fit_model", model=spec.name, selector=spec.selector) as resource:
            frame, days = training_data(data, spec)
            if frame.height == 0:
                raise ValueError("No informative training examples")
            columns = SELECTOR_COLUMNS if spec.selector else MODEL_COLUMNS
            categories = {
                column: {value: index for index, value in enumerate(sorted(frame[column].unique()))}
                for column in columns
                if column in CAT_FEATURES
            }
            values = lightgbm_values(frame, columns, categories)
            parameters = {
                "n_estimators": data.expanded.selector_iterations
                if spec.selector
                else data.config.iterations,
                "num_leaves": data.expanded.selector_leaves if spec.selector else 31,
                "learning_rate": data.config.learning_rate,
                "min_child_samples": 20,
                "reg_lambda": 1.0,
                "random_state": data.config.seed,
                "n_jobs": data.config.threads,
                "deterministic": True,
                "force_col_wise": True,
                "verbosity": -1,
            }
            model = (
                LGBMClassifier(objective="binary", **parameters)
                if spec.selector
                else LGBMRanker(
                    objective="lambdarank", lambdarank_truncation_level=10, **parameters
                )
            )
            options = {
                "feature_name": columns,
                "categorical_feature": [columns.index(c) for c in categories],
            }
            if not spec.selector:
                options["group"] = group_sizes(frame)
            started = perf_counter()
            model.fit(values, frame["label"].to_numpy(), **options)
            fit_seconds = perf_counter() - started
            temporary = directory / "model.tmp.txt"
            model.booster_.save_model(str(temporary))
            temporary.replace(directory / "model.txt")
            pl.DataFrame(
                {"feature": columns, "gain": model.booster_.feature_importance("gain")}
            ).sort("gain", descending=True).write_csv(directory / "feature_importance.csv")
            metadata = {
                "specification": asdict(spec),
                "columns": columns,
                "categories": categories,
                "parameters": parameters,
                "fit_seconds": fit_seconds,
                "train_groups": frame["request_id"].n_unique(),
                "train_rows": frame.height,
                "positive_rows": int(frame["label"].sum()),
                "by_day": days,
                "run_id": run.info.run_id,
            }
        metadata["fit_resources"] = resource
        write_json(metadata_path, metadata)
        tracking.log_dict(run.info.run_id, metadata, "model.json")
        tracking.log_artifact(run.info.run_id, str(directory / "model.txt"))
        tracking.log_batch(
            run.info.run_id,
            params=[
                Param("family", spec.family),
                Param("limit", str(spec.limit)),
                Param("training_negatives", str(data.expanded.negative_count)),
                Param("selector", str(spec.selector)),
            ],
        )
        tracking.set_terminated(run.info.run_id, status="FINISHED")
        print(
            f"Fitted {spec.name}, groups={metadata['train_groups']}, seconds={fit_seconds:.1f}",
            flush=True,
        )
        return model.booster_, metadata
    except BaseException:
        tracking.set_terminated(run.info.run_id, status="FAILED")
        raise


def predict(model: Booster, frame: pl.DataFrame, metadata: dict, threads: int) -> np.ndarray:
    return model.predict(
        lightgbm_values(frame, metadata["columns"], metadata["categories"]), num_threads=threads
    )


def evaluate(data: ExpandedData, spec: ModelSpec, split: str) -> list[dict[str, Any]]:
    if split == "test" and not (data.output / "selection.json").exists():
        raise ValueError("Freeze validation selection before evaluating control days")
    directory = data.output / "models" / spec.name
    saved = directory / f"{split}.csv"
    if saved.exists():
        return pl.read_csv(saved).to_dicts()
    model, metadata = fit(data, spec)
    days = data.protocol.validation_days if split == "validation" else data.protocol.test_days
    rows = []
    for day in days:
        frame = pl.read_parquet(feature_file(data, day, spec)).filter(
            pl.col("candidate_rank") <= spec.limit
        )
        with measure(
            data.output, "score_model", model=spec.name, day=day, rows=frame.height
        ) as resource:
            scores = predict(model, frame, metadata, data.config.threads)
        ranked = rank_predictions(frame, scores)
        queries = pl.read_parquet(data.prepared / str(day) / "queries.parquet")
        targets = pl.read_parquet(data.prepared / str(day) / "targets.parquet")
        metrics = query_metrics(queries, targets, ranked)
        metrics.write_parquet(directory / f"{split}_{day}_metrics.parquet")
        ranked.filter(pl.col("rank") <= 10).write_parquet(
            directory / f"{split}_{day}_top10.parquet"
        )
        candidates = frame.select("request_id", "item_id", pl.col("candidate_rank").alias("rank"))
        upper = coverage(targets, candidates, spec.limit)
        row = {
            "name": spec.name,
            "family": spec.family,
            "limit": spec.limit,
            "split": split,
            "day": day,
            **summarize_metrics(metrics),
            "candidate_recall": upper["candidate_recall"].mean(),
            "oracle_ndcg_10": upper["oracle_ndcg_10"].mean(),
            "candidate_rows": frame.height,
            "scored_queries": frame["request_id"].n_unique(),
            "fit_seconds": metadata["fit_seconds"],
            "score_seconds": resource["seconds"],
            "train_groups": metadata["train_groups"],
            "train_rows": metadata["train_rows"],
            "score_peak_rss_bytes": resource["peak_process_rss_bytes"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    pl.DataFrame(rows).write_csv(saved)
    tracking = client(data)
    total_queries = sum(row["queries"] for row in rows)
    total_positive = sum(row["queries_with_targets"] for row in rows)
    for key in [
        "ndcg_10",
        "ndcg_10_positive",
        "candidate_recall",
        "oracle_ndcg_10",
        "recall_100_positive",
    ]:
        weight = "queries" if key == "ndcg_10" else "queries_with_targets"
        denominator = total_queries if weight == "queries" else total_positive
        tracking.log_metric(
            metadata["run_id"],
            f"{split}_{key}",
            sum(row[key] * row[weight] for row in rows) / denominator,
        )
    return rows
