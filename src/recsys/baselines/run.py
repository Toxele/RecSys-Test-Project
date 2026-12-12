from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import polars as pl
from mlflow import MlflowClient
from mlflow.entities import Param

from recsys.baseline_data import DAY_US, BaselineConfig, dataset_manifest, prepare_all
from recsys.baselines.common import (
    ClassicConfig,
    assert_eligible,
    complete_ranking,
    ensure_config,
    prepare_interactions,
)
from recsys.baselines.covisitation.model import fit_neighbors, score_seeds
from recsys.baselines.implicit_als.model import fit_market, score_user
from recsys.baselines.personalized.model import make_profiles
from recsys.baselines.popularity.model import Popularity
from recsys.metrics import query_metrics, summarize_metrics

METHODS = ["popularity", "covisitation", "personalized", "implicit_als"]


def predict_cutoff(
    config: ClassicConfig,
    protocol: BaselineConfig,
    day: int,
    prepared: Path,
    methods: list[str],
    dataset: dict[str, object],
) -> tuple[dict[str, pl.DataFrame], pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    queries = pl.read_parquet(prepared / "queries.parquet")
    targets = pl.read_parquet(prepared / "targets.parquet")
    catalog = pl.scan_parquet(Path(protocol.data_dir) / "catalog.parquet")
    anchors = catalog.join(
        queries.select(pl.col("anchor_item_id").alias("item_id")).unique().lazy(),
        on="item_id",
        how="semi",
    ).collect(engine="streaming")
    queries = queries.join(
        anchors.rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"}),
        on="anchor_item_id",
        how="inner",
    )
    markets = (
        queries.select("microcat_id", "region_id")
        .unique()
        .sort("microcat_id", "region_id")
        .with_row_index("market_id")
    )
    queries = queries.join(markets, on=["microcat_id", "region_id"], how="inner")
    current = (
        catalog.join(markets.lazy(), on=["microcat_id", "region_id"], how="inner")
        .select("item_id", "location_id", "market_id")
        .collect(engine="streaming")
    )
    print(
        f"day={day}: preparing shared training interactions for {markets.height} markets",
        flush=True,
    )
    interactions = prepare_interactions(config, protocol, day, markets, dataset)
    print(f"day={day}: {interactions.height} user-item-day records", flush=True)
    sample_path = (
        Path(protocol.output_dir) / f"user_sample_{protocol.sample_modulo}_{protocol.seed}.parquet"
    )
    if not sample_path.exists() and protocol.prepared_dir:
        sample_path = Path(protocol.prepared_dir).parent / sample_path.name
    events = pl.read_parquet(sample_path)
    contacts = (
        events.filter(
            (pl.col("event_time_offset_us") <= day * DAY_US)
            & (pl.col("event_type") == "first_text_message")
        )
        .select("user_id", "item_id")
        .unique()
    )
    contact_map = {
        row["user_id"]: set(row["items"])
        for row in contacts.group_by("user_id")
        .agg(pl.col("item_id").alias("items"))
        .iter_rows(named=True)
    }
    profiles = make_profiles(events, queries, markets, day, config)
    interaction_parts = interactions.partition_by("market_id", as_dict=True)
    empty = interactions.clear()
    del interactions, events
    catalog_parts = current.partition_by("market_id", as_dict=True)
    outputs: dict[str, list[dict[str, object]]] = {name: [] for name in methods}
    timings = dict.fromkeys(methods, 0.0)
    start = perf_counter()
    for market_number, (key, group_queries) in enumerate(
        queries.partition_by("market_id", as_dict=True).items(), 1
    ):
        group = interaction_parts.pop(key, empty)
        active = catalog_parts[key]
        before = perf_counter()
        popularity = Popularity(active, group, day)
        timings["popularity"] = timings.get("popularity", 0) + perf_counter() - before
        query_rows = group_queries.to_dicts()
        graph = {}
        if group.height and any(name in methods for name in ("covisitation", "personalized")):
            seed_ids = np.array(
                sorted({item for row in query_rows for item, _ in profiles[row["request_id"]]}),
                dtype=np.int64,
            )
            before = perf_counter()
            graph = fit_neighbors(group, popularity.item_ids, seed_ids, config, day)
            duration = perf_counter() - before
            for name in ("covisitation", "personalized"):
                if name in methods:
                    timings[name] += duration
        als = None
        if "implicit_als" in methods and group.height:
            before = perf_counter()
            als = fit_market(group, day, config)
            timings["implicit_als"] += perf_counter() - before
        for request in query_rows:
            fallback_scores = popularity.scores(request["anchor_location_id"])
            excluded = contact_map.get(request["user_id"], set())
            for name in methods:
                before = perf_counter()
                if name == "popularity":
                    ids, scores = popularity.item_ids, fallback_scores
                elif name in ("covisitation", "personalized"):
                    seeds = (
                        [(request["anchor_item_id"], 1.0)]
                        if name == "covisitation"
                        else profiles[request["request_id"]]
                    )
                    ids, scores = score_seeds(seeds, graph)
                elif als is not None:
                    ids, scores = score_user(request["user_id"], *als, popularity.item_ids)
                else:
                    ids, scores = np.array([], dtype=np.int64), np.array([], dtype=np.float32)
                outputs[name].extend(
                    complete_ranking(
                        request,
                        ids,
                        scores,
                        popularity.item_ids,
                        fallback_scores,
                        excluded,
                        config.top_k,
                    )
                )
                timings[name] += perf_counter() - before
        if market_number % 50 == 0:
            print(
                f"day={day}: {market_number}/{markets.height} markets, "
                f"{perf_counter() - start:.1f}s",
                flush=True,
            )
    predictions = {
        name: pl.DataFrame(rows).sort("request_id", "rank") for name, rows in outputs.items()
    }
    diagnostics = []
    for name, frame in predictions.items():
        assert_eligible(frame, queries, current, contacts)
        native = frame.filter(pl.col("source") == "model")
        diagnostics.append(
            {
                "day": day,
                "method": name,
                "seconds": timings[name],
                "native_rows": native.height,
                "total_rows": frame.height,
                "queries_with_native": native["request_id"].n_unique(),
            }
        )
    return predictions, queries, targets, pl.DataFrame(diagnostics)


def run(config: ClassicConfig, methods: list[str], *, prepare_fn: Callable = prepare_all) -> None:
    ensure_config(config)
    protocol = BaselineConfig.load(Path(config.protocol_config))
    prepared = [(day, split, path) for day, split, path in prepare_fn(protocol) if split != "train"]
    dataset = dataset_manifest(protocol)
    output = Path(config.output_dir)
    source_files = [
        *sorted(Path(__file__).parent.rglob("*.py")),
        Path(__file__).parents[1] / "metrics.py",
    ]
    signature = hashlib.sha256(b"".join(path.read_bytes() for path in source_files)).hexdigest()
    client = MlflowClient(tracking_uri=config.tracking_uri)
    experiment = client.get_experiment_by_name(config.name)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(config.name)
    )
    records, diagnostic_frames = [], []
    for day, split, path in prepared:
        directory = output / str(day)
        directory.mkdir(exist_ok=True)
        pending = []
        for method in methods:
            saved = directory / f"{method}.json"
            compatible = (
                saved.exists() and json.loads(saved.read_text()).get("signature") == signature
            )
            if not (directory / f"{method}.parquet").exists() or not compatible:
                pending.append(method)
        if pending:
            predictions, queries, targets, diagnostics = predict_cutoff(
                config, protocol, day, path, pending, dataset
            )
            diagnostic_frames.append(diagnostics)
            for method, frame in predictions.items():
                frame.write_parquet(directory / f"{method}.parquet")
                (directory / f"{method}.json").write_text(
                    json.dumps({"signature": signature}), encoding="utf-8"
                )
        else:
            queries = pl.read_parquet(path / "queries.parquet")
            targets = pl.read_parquet(path / "targets.parquet")
        for method in methods:
            predictions = pl.read_parquet(directory / f"{method}.parquet")
            metrics = query_metrics(queries, targets, predictions)
            metrics.write_parquet(directory / f"{method}_metrics.parquet")
            native = predictions.filter(pl.col("source") == "model")
            native_metrics = query_metrics(queries, targets, native)
            values = summarize_metrics(metrics)
            positive = metrics.filter(pl.col("relevant_items") > 0)
            record = {
                "day": day,
                "split": split,
                "method": method,
                **values,
                "native_recall_100_positive": summarize_metrics(native_metrics)[
                    "recall_100_positive"
                ],
                "target_queries_with_hit_pct": 100 * (positive["hits_100"] > 0).mean(),
            }
            records.append(record)
            print(json.dumps(record), flush=True)
    if diagnostic_frames:
        pl.concat(diagnostic_frames).write_csv(output / "timings.csv")
    result = pl.DataFrame(records)
    existing = output / "comparison.csv"
    if existing.exists():
        previous = pl.read_csv(existing).join(
            result.select("day", "method"), on=["day", "method"], how="anti"
        )
        result = pl.concat([previous, result], how="diagonal_relaxed")
    result.sort("method", "day").write_csv(existing)
    for method in methods:
        active = client.create_run(
            experiment_id,
            tags={
                "mlflow.runName": method,
                "question_id": "classic_retrieval",
                "code_sha256": signature,
            },
        )
        run_id = active.info.run_id
        try:
            client.log_dict(run_id, asdict(config), "config.json")
            client.log_dict(run_id, dataset, "dataset.json")
            client.log_batch(
                run_id,
                params=[
                    Param("method", method),
                    Param("fit_days", str(config.fit_days)),
                    Param("top_k", str(config.top_k)),
                    Param("seed", str(config.seed)),
                ],
            )
            for split in ("validation", "test"):
                part = [
                    pl.read_parquet(output / str(day) / f"{method}_metrics.parquet")
                    for day, role, _ in prepared
                    if role == split
                ]
                for name, value in summarize_metrics(pl.concat(part)).items():
                    client.log_metric(run_id, f"{split}_{name}", value)
            client.log_artifact(run_id, str(existing))
            for day, _, _ in prepared:
                client.log_artifact(
                    run_id,
                    str(output / str(day) / f"{method}_metrics.parquet"),
                    artifact_path=str(day),
                )
                client.log_artifact(
                    run_id, str(output / str(day) / f"{method}.parquet"), artifact_path=str(day)
                )
            client.set_terminated(run_id, status="FINISHED")
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Four classical recommendation baselines")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/classic.toml"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    run(ClassicConfig.load(args.config), args.methods)


if __name__ == "__main__":
    main()
