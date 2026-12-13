from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
import shutil
import tomllib
from pathlib import Path
from time import perf_counter

import polars as pl
from lightgbm import LGBMRanker
from mlflow import MlflowClient

from recsys.baseline import paired_interval, rank_predictions
from recsys.baseline_data import CAT_FEATURES, DAY_US, FEATURE_SETS
from recsys.benchmarks.data import Data, ResearchConfig, features
from recsys.benchmarks.source_features import SOURCE_COLUMNS
from recsys.benchmarks.training import lightgbm_values, sample_negatives
from recsys.expanded.config import write_json
from recsys.metrics import query_metrics, summarize_metrics
from recsys.reranking.data import group_sizes

KEYS = ["request_id", "item_id"]
MARKET = ["user_id", "microcat_id", "region_id"]
COLUMNS = [*FEATURE_SETS["no_week"], *SOURCE_COLUMNS]


def ranked(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.sort(
        ["request_id", "score", "item_id"], descending=[False, True, False]
    ).with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank"))


def prepare(data: Data, cfg: dict, output: Path, day: int) -> None:
    directory = output / str(day)
    marker = directory / "complete.json"
    if marker.exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    old = data.output / str(day)
    queries = pl.read_parquet(old / "scored_queries.parquet")
    targets = pl.read_parquet(old / "targets.parquet")
    events = pl.read_parquet(old / "user_history.parquet")
    assert events["event_time_offset_us"].max() <= day * DAY_US
    base = pl.read_parquet(old / "weighted_p2_f1.parquet")
    base = base.select(*KEYS, "rank", (1 / (cfg["rrf_offset"] + pl.col("rank"))).alias("score"))
    recent = events.filter(pl.col("event_time_offset_us") > (day - cfg["memory_days"]) * DAY_US)
    memory = (
        recent.with_columns(
            (
                2.0
                ** (
                    -(day * DAY_US - pl.col("event_time_offset_us"))
                    / DAY_US
                    / cfg["memory_half_life_days"]
                )
                * pl.when(pl.col("event_type") == "favorite").then(3).otherwise(1)
            ).alias("weight")
        )
        .group_by("user_id", "item_id")
        .agg(pl.col("weight").sum().alias("score"))
    )
    contacts = (
        events.filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id")
        .unique()
    )
    memory = (
        memory.join(data.catalog, on="item_id")
        .join(queries.select("request_id", *MARKET, "anchor_item_id"), on=MARKET)
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(contacts, on=["user_id", "item_id"], how="anti")
    )
    assert memory.join(contacts, on=["user_id", "item_id"]).is_empty()
    memory = ranked(memory).filter(pl.col("rank") <= cfg["memory_items"])
    combined = (
        pl.concat(
            [
                base.select(*KEYS, "score"),
                memory.select(
                    "request_id",
                    pl.col("item_id").cast(pl.Int64),
                    (1 / (cfg["rrf_offset"] + pl.col("rank"))).alias("score"),
                ),
            ]
        )
        .group_by(KEYS)
        .agg(pl.col("score").sum())
    )
    updated = ranked(combined).filter(pl.col("rank") <= cfg["budget"])
    # Reuse identical feature values for common items, compute only newly retrieved items.
    old_features = pl.read_parquet(old / "features_weighted_p2_f1_sources.parquet")
    missing = updated.join(old_features.select(KEYS), on=KEYS, how="anti")
    if missing.height:
        new_features = features(
            missing, queries, targets, data.item_stats(day), events, data.catalog, day
        )
        for source in ["fixed", "personalized", "covisitation"]:
            source_frame = pl.read_parquet(old / f"{source}.parquet")
            expressions = [*KEYS, pl.col("rank").alias(f"source_{source}_rank")]
            if source != "fixed":
                expressions.append(
                    (pl.col("source") == "model").cast(pl.Int8).alias(f"source_{source}_native")
                )
            new_features = new_features.join(source_frame.select(expressions), on=KEYS, how="left")
        new_features = new_features.with_columns(
            pl.col(
                "source_fixed_rank", "source_personalized_rank", "source_covisitation_rank"
            ).fill_null(101),
            pl.col("source_personalized_native", "source_covisitation_native").fill_null(0),
        )
        union = pl.concat([old_features, new_features], how="diagonal_relaxed")
    else:
        union = old_features
    union = union.select(*KEYS, "label", *[c for c in COLUMNS if c != "retrieval_score"])
    for arm, pool in [("without_memory", base), ("with_memory", updated)]:
        assert not pool.select(KEYS).is_duplicated().any()
        assert pool["request_id"].n_unique() == queries.height
        assert pool.group_by("request_id").len()["len"].max() <= cfg["budget"]
        frame = pool.select(*KEYS, pl.col("score").alias("retrieval_score")).join(union, on=KEYS)
        assert frame.height == pool.height
        assert frame.select(pl.any_horizontal(pl.all().is_null()).any()).item() is False
        frame.write_parquet(directory / f"{arm}.parquet")
        pool.write_parquet(directory / f"{arm}_candidates.parquet")
    write_json(
        marker,
        {"day": day, "new_feature_rows": missing.height, "seconds": perf_counter() - started},
    )
    print(
        f"Prepared day={day}, new features={missing.height}, {perf_counter() - started:.1f}s",
        flush=True,
    )


def run() -> None:
    config_path = Path("configs/experiments/memory_ranker.toml")
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    signature_files = [
        config_path,
        Path(__file__),
        Path("uv.lock"),
        *Path("src/recsys/benchmarks").glob("*.py"),
        Path("src/recsys/baseline.py"),
        Path("src/recsys/metrics.py"),
    ]
    contract = {
        "config": cfg,
        "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in signature_files},
    }
    contract_path = output / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text(encoding="utf-8")) != contract:
        raise ValueError("Experiment changed, use a fresh output directory")
    write_json(contract_path, contract)
    for path in signature_files:
        destination = output / "source" / (path.name if path.is_absolute() else path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    data = Data(ResearchConfig.load(Path(cfg["research_config"])))
    frozen = json.loads((data.output / "experiment_retrieval.json").read_text(encoding="utf-8"))
    for name, stats in frozen["protocol"]["input_stats"].items():
        source = data.raw / name
        assert (
            source.stat().st_size == stats["bytes"]
            and source.stat().st_mtime_ns == stats["mtime_ns"]
        )
    assert max(cfg["train_days"]) + 1 <= min(cfg["validation_days"])
    for day in cfg["train_days"] + cfg["validation_days"]:
        prepare(data, cfg, output, day)
    tracking = MlflowClient(tracking_uri=data.config.tracking_uri)
    experiment = tracking.get_experiment_by_name(cfg["name"])
    experiment_id = (
        experiment.experiment_id if experiment else tracking.create_experiment(cfg["name"])
    )
    summary, evaluations = [], {}
    for arm in ["without_memory", "with_memory"]:
        directory = output / arm
        directory.mkdir(exist_ok=True)
        parts, day_stats = [], []
        for day in cfg["train_days"]:
            frame = pl.read_parquet(output / str(day) / f"{arm}.parquet")
            targets = pl.read_parquet(data.output / str(day) / "targets.parquet")
            frame = frame.join(targets.select("request_id").unique(), on="request_id", how="semi")
            sampled = sample_negatives(frame, cfg["negative_count"], cfg["seed"], hard=False)
            # Keep zero-positive groups as well, preserving the same training query population.
            day_stats.append(
                {
                    "day": day,
                    "queries": sampled["request_id"].n_unique(),
                    "positive_rows": int(sampled["label"].sum()),
                    "rows": sampled.height,
                }
            )
            parts.append(sampled.select("request_id", "item_id", "label", *COLUMNS))
        train = pl.concat(parts).sort("request_id", "item_id")
        categories = {
            c: {v: i for i, v in enumerate(sorted(train[c].unique()))}
            for c in COLUMNS
            if c in CAT_FEATURES
        }
        params = {
            "n_estimators": cfg["iterations"],
            "num_leaves": cfg["num_leaves"],
            "learning_rate": cfg["learning_rate"],
            "min_child_samples": 20,
            "reg_lambda": 1.0,
            "random_state": cfg["seed"],
            "n_jobs": cfg["threads"],
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }
        values = lightgbm_values(train, COLUMNS, categories)
        model = LGBMRanker(objective="lambdarank", lambdarank_truncation_level=10, **params)
        started = perf_counter()
        model.fit(
            values,
            train["label"].to_numpy(),
            group=group_sizes(train),
            feature_name=COLUMNS,
            categorical_feature=[COLUMNS.index(c) for c in categories],
        )
        elapsed = perf_counter() - started
        model.booster_.save_model(str(directory / "model.txt"))
        metadata = {
            "parameters": params,
            "features": COLUMNS,
            "categories": categories,
            "training_days": day_stats,
            "train_queries": train["request_id"].n_unique(),
            "train_rows": train.height,
            "fit_seconds": elapsed,
        }
        write_json(directory / "model.json", metadata)
        del train, parts, values
        daily = []
        for day in cfg["validation_days"]:
            frame = pl.read_parquet(output / str(day) / f"{arm}.parquet")
            scores = model.predict(
                lightgbm_values(frame, COLUMNS, categories), num_threads=cfg["threads"]
            )
            ranked_frame = rank_predictions(frame, scores)
            q = pl.read_parquet(data.prepared / str(day) / "queries.parquet")
            targets = pl.read_parquet(data.prepared / str(day) / "targets.parquet")
            metrics = query_metrics(q, targets, ranked_frame)
            assert metrics["relevant_items"].sum() == targets.height
            metrics.write_parquet(directory / f"{day}_metrics.parquet")
            ranked_frame.filter(pl.col("rank") <= 10).write_parquet(
                directory / f"{day}_top10.parquet"
            )
            daily.append(metrics)
        combined = pl.concat(daily)
        combined.write_parquet(directory / "validation_metrics.parquet")
        evaluations[arm] = combined
        row = {
            "arm": arm,
            "fit_seconds": elapsed,
            "train_queries": metadata["train_queries"],
            "train_rows": metadata["train_rows"],
            **summarize_metrics(combined),
        }
        summary.append(row)
        tracked = tracking.create_run(experiment_id, tags={"mlflow.runName": arm})
        tracking.log_dict(tracked.info.run_id, metadata, "model.json")
        tracking.log_dict(tracked.info.run_id, contract, "contract.json")
        tracking.log_artifact(tracked.info.run_id, str(directory / "model.txt"))
        for key in ["ndcg_10_positive", "recall_100_positive", "fit_seconds"]:
            tracking.log_metric(tracked.info.run_id, key, row[key])
        tracking.set_terminated(tracked.info.run_id)
        print(json.dumps(row), flush=True)
    assert summary[0]["train_queries"] == summary[1]["train_queries"]
    assert (
        evaluations["without_memory"]
        .select("request_id", "relevant_items")
        .sort("request_id")
        .equals(
            evaluations["with_memory"].select("request_id", "relevant_items").sort("request_id")
        )
    )
    interval = paired_interval(
        evaluations["without_memory"].filter(pl.col("relevant_items") > 0),
        evaluations["with_memory"].filter(pl.col("relevant_items") > 0),
        cfg["seed"],
    )
    write_json(output / "paired_interval.json", interval)
    pl.DataFrame(summary).write_csv(output / "comparison.csv")
    write_json(
        output / "complete.json",
        {
            "same_training_queries": True,
            "same_validation_population": True,
            "same_features_and_parameters": True,
            "control_days_opened": False,
        },
    )
    print(json.dumps(interval), flush=True)


if __name__ == "__main__":
    run()
