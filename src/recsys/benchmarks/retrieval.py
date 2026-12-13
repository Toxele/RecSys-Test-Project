from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from recsys.baseline_data import DAY_US, BaselineConfig, dataset_manifest
from recsys.baselines.common import (
    ClassicConfig,
    assert_eligible,
    complete_ranking,
    prepare_interactions,
    top_indices,
)
from recsys.baselines.covisitation.model import fit_neighbors, score_seeds
from recsys.baselines.implicit_als.model import fit_market
from recsys.baselines.personalized.model import make_profiles
from recsys.baselines.popularity.model import Popularity
from recsys.benchmarks.data import Data, ResearchConfig, fixed_candidates, freeze, pair_stats
from recsys.metrics import query_metrics, summarize_metrics

SOURCES = ["fixed", "popularity", "covisitation", "personalized", "implicit_als"]
SCHEMA = {
    "request_id": pl.String,
    "item_id": pl.Int64,
    "rank": pl.Int64,
    "score": pl.Float64,
    "source": pl.String,
}


def fuse(frames: list[pl.DataFrame], offset: int, limit: int) -> pl.DataFrame:
    return (
        pl.concat(frames)
        .group_by("request_id", "item_id")
        .agg((1.0 / (offset + pl.col("rank"))).sum().alias("score"))
        .sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(
            pl.col("item_id").cum_count().over("request_id").cast(pl.Int64).alias("rank"),
            pl.lit("rrf").alias("source"),
        )
        .filter(pl.col("rank") <= limit)
        .select(list(SCHEMA))
    )


class Writer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.writer: pq.ParquetWriter | None = None

    def write(self, frame: pl.DataFrame) -> None:
        if not frame.height:
            return
        arrow = frame.select(list(SCHEMA)).cast(SCHEMA).to_arrow()
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, arrow.schema, compression="zstd")
        self.writer.write_table(arrow)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        else:
            pl.DataFrame(schema=SCHEMA).write_parquet(self.path)


def als_top(
    queries: list[dict[str, Any]],
    active_ids: np.ndarray,
    fitted: tuple[Any, Any, Any],
    contacts: dict[int, set[int]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    users, items, model = fitted
    columns = np.searchsorted(items, active_ids)
    valid = columns < len(items)
    valid[valid] &= items[columns[valid]] == active_ids[valid]
    columns, ids = columns[valid], active_ids[valid]
    right = model.item_factors[columns].T.copy()
    result = {}
    for start in range(0, len(queries), 16):
        batch = queries[start : start + 16]
        positions = np.searchsorted(users, [row["user_id"] for row in batch])
        known = positions < len(users)
        for index, row in enumerate(batch):
            known[index] = known[index] and users[positions[index]] == row["user_id"]
        selected = np.flatnonzero(known)
        if len(selected):
            scores = model.user_factors[positions[selected]] @ right
            for offset, index in enumerate(selected):
                row = batch[index]
                excluded = contacts.get(row["user_id"], set()) | {row["anchor_item_id"]}
                chosen = top_indices(ids, scores[offset], 100, excluded)
                result[row["request_id"]] = ids[chosen], scores[offset, chosen]
    return result


def predict_day(
    data: Data,
    classic: ClassicConfig,
    day: int,
    methods: list[str],
    *,
    factor_sink: Callable[[int, pl.DataFrame, tuple, set[int]], None] | None = None,
) -> None:
    output = data.output / str(day)
    output.mkdir(exist_ok=True)
    pending = [method for method in methods if not (output / f"{method}.complete.json").exists()]
    if factor_sink is not None and "implicit_als" in methods and "implicit_als" not in pending:
        pending.append("implicit_als")
    if not pending:
        return
    queries, targets, _ = data.selected(day)
    queries.write_parquet(output / "scored_queries.parquet")
    targets.write_parquet(output / "targets.parquet")
    methods = sorted(set(pending))
    need_als = "implicit_als" in methods
    # Unions are reconstructed from saved sources after all source files are closed.
    protocol = replace(
        BaselineConfig.load(Path("configs/experiments/baseline.toml")),
        data_dir=data.protocol.data_dir,
    )
    markets = (
        queries.select("microcat_id", "region_id")
        .unique()
        .sort("microcat_id", "region_id")
        .with_row_index("market_id")
    )
    queries = queries.join(markets, on=["microcat_id", "region_id"])
    current = data.catalog.join(markets, on=["microcat_id", "region_id"]).select(
        "item_id", "location_id", "market_id"
    )
    events_path = output / "user_history.parquet"
    if not events_path.exists():
        data.history(day, queries.select("user_id")).write_parquet(events_path)
    events = pl.read_parquet(events_path)
    contacts = (
        data.first_contacts.filter(pl.col("first_contact_us") <= day * DAY_US)
        .join(queries.select("user_id").unique(), on="user_id", how="semi")
        .select("user_id", "item_id")
    )
    contact_map = {
        row["user_id"]: set(row["items"])
        for row in contacts.group_by("user_id")
        .agg(pl.col("item_id").alias("items"))
        .iter_rows(named=True)
    }
    profiles = make_profiles(events, queries, markets, day, classic)
    fixed = None
    if "fixed" in methods:
        stats = data.item_stats(day)
        fixed = fixed_candidates(queries, data.catalog, stats, pair_stats(events), contacts)
        fixed.write_parquet(output / "fixed_features_ranks.parquet")
        del stats
    del events
    matrix = prepare_interactions(classic, protocol, day, markets, dataset_manifest(protocol))
    if matrix["last_us"].max() > day * DAY_US:
        raise ValueError("Future event in ALS/co-visitation snapshot")
    max_input_us = matrix["last_us"].max()
    parts = matrix.partition_by("market_id", as_dict=True)
    empty = matrix.clear()
    del matrix
    catalogs = current.partition_by("market_id", as_dict=True)
    writers = {name: Writer(output / f"{name}.parquet") for name in methods}
    durations = dict.fromkeys(methods, 0.0)
    components = {
        "graph_fit_seconds": 0.0,
        "als_fit_seconds": 0.0,
        "als_retrieval_seconds": 0.0,
        "factor_capture_seconds": 0.0,
    }
    started = perf_counter()
    fixed_parts = fixed.partition_by("request_id", as_dict=True) if fixed is not None else {}
    for number, (key, group_queries) in enumerate(
        queries.partition_by("market_id", as_dict=True).items(), 1
    ):
        group = parts.pop(key, empty)
        active = catalogs[key]
        rows = group_queries.to_dicts()
        popularity = Popularity(active, group, day)
        maximum_exclusions = max(len(contact_map.get(row["user_id"], set())) for row in rows) + 1
        fallback = {}
        for location in group_queries["anchor_location_id"].unique():
            values = popularity.scores(location)
            indices = top_indices(popularity.item_ids, values, 100 + maximum_exclusions, set())
            fallback[location] = popularity.item_ids[indices], values[indices]
        graph = {}
        if group.height and any(name in methods for name in ["covisitation", "personalized"]):
            seeds = np.array(
                sorted({item for row in rows for item, _ in profiles[row["request_id"]]}),
                dtype=np.int64,
            )
            before = perf_counter()
            graph = fit_neighbors(group, popularity.item_ids, seeds, classic, day)
            components["graph_fit_seconds"] += perf_counter() - before
            for name in ["covisitation", "personalized"]:
                if name in durations:
                    durations[name] += perf_counter() - before
        als = {}
        fitted = None
        candidate_items: set[int] = set()
        if need_als and group.height:
            before = perf_counter()
            fitted = fit_market(group, day, classic)
            components["als_fit_seconds"] += perf_counter() - before
            retrieving = perf_counter()
            als = als_top(rows, popularity.item_ids, fitted, contact_map)
            components["als_retrieval_seconds"] += perf_counter() - retrieving
            if factor_sink is None:
                del fitted
                fitted = None
            durations["implicit_als"] += perf_counter() - before
        for start in range(0, len(rows), 128):
            batch = rows[start : start + 128]
            outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in methods}
            for row in batch:
                fallback_ids, fallback_scores = fallback[row["anchor_location_id"]]
                for name in methods:
                    before = perf_counter()
                    if name == "fixed":
                        frame = fixed_parts.get((row["request_id"],))
                        if frame is not None:
                            outputs[name].extend(
                                {**record, "source": "model"}
                                for record in frame.select(
                                    "request_id", "item_id", "rank", "score"
                                ).to_dicts()
                            )
                    else:
                        if name == "popularity":
                            ids, scores = fallback_ids, fallback_scores
                        elif name in ["covisitation", "personalized"]:
                            seeds = (
                                [(row["anchor_item_id"], 1.0)]
                                if name == "covisitation"
                                else profiles[row["request_id"]]
                            )
                            ids, scores = score_seeds(seeds, graph)
                        else:
                            ids, scores = als.get(
                                row["request_id"],
                                (np.array([], dtype=np.int64), np.array([], dtype=np.float32)),
                            )
                        outputs[name].extend(
                            complete_ranking(
                                row,
                                ids,
                                scores,
                                fallback_ids,
                                fallback_scores,
                                contact_map.get(row["user_id"], set()),
                                100,
                            )
                        )
                    durations[name] += perf_counter() - before
            for name, records in outputs.items():
                frame = (
                    pl.DataFrame(records, schema=SCHEMA) if records else pl.DataFrame(schema=SCHEMA)
                )
                assert_eligible(frame, group_queries, active, contacts)
                writers[name].write(frame)
                if factor_sink is not None:
                    candidate_items.update(frame["item_id"].to_list())
        if factor_sink is not None and fitted is not None:
            saving = perf_counter()
            factor_sink(int(key[0]), group_queries, fitted, candidate_items)
            components["factor_capture_seconds"] += perf_counter() - saving
            del fitted
        if number % 100 == 0:
            print(
                f"day={day}: {number}/{markets.height} markets, {perf_counter() - started:.1f}s",
                flush=True,
            )
    for name, writer in writers.items():
        writer.close()
        metadata = {
            "day": day,
            "method": name,
            "seconds": durations[name],
            "scored_queries": queries.height,
            "max_input_us": max_input_us,
            "cutoff_us": day * DAY_US,
            "scope": "all target queries plus fixed hash background sample",
        }
        (output / f"{name}.complete.json").write_text(json.dumps(metadata), encoding="utf-8")
    (output / "generation_components.json").write_text(
        json.dumps(
            {
                **components,
                "queries": queries.height,
                "methods": methods,
                "market_loop_seconds": perf_counter() - started,
            }
        ),
        encoding="utf-8",
    )


def unions(output: Path, offset: int) -> list[str]:
    names = []
    for name, sources in [("union_light", SOURCES[:-1]), ("union_all", SOURCES)]:
        if not all((output / f"{source}.complete.json").exists() for source in sources):
            continue
        if not (output / f"{name}.complete.json").exists():
            frames = [pl.read_parquet(output / f"{source}.parquet") for source in sources]
            merged = fuse(frames, offset, 500)
            merged.write_parquet(output / f"{name}_pool.parquet")
            merged.filter(pl.col("rank") <= 100).write_parquet(output / f"{name}.parquet")
            (output / f"{name}.complete.json").write_text(
                json.dumps({"sources": sources}), encoding="utf-8"
            )
        names.extend([name, f"{name}_pool"])
    return names


def measure(data: Data, day: int, methods: list[str]) -> list[dict[str, Any]]:
    output = data.output / str(day)
    queries = pl.read_parquet(data.prepared / str(day) / "queries.parquet")
    targets = pl.read_parquet(data.prepared / str(day) / "targets.parquet")
    counts = targets.group_by("request_id").len(name="relevant")
    discounts = [
        sum(1 / math.log2(rank + 1) for rank in range(1, count + 1)) for count in range(11)
    ]
    records = []
    for name in methods:
        ranked = pl.read_parquet(output / f"{name}.parquet")
        metrics = query_metrics(queries, targets, ranked)
        values = summarize_metrics(metrics)
        metrics.write_parquet(output / f"{name}_metrics.parquet")
        record = {
            "day": day,
            "method": name,
            "candidate_budget": 500 if name.endswith("_pool") else 100,
            **values,
        }
        hits = ranked.join(targets, on=["request_id", "item_id"], how="inner")
        for k in [20, 50, 100, *([500] if name.endswith("_pool") else [])]:
            found = counts.join(
                hits.filter(pl.col("rank") <= k).group_by("request_id").len(name="hits"),
                on="request_id",
                how="left",
            ).with_columns(pl.col("hits").fill_null(0))
            record[f"recall_{k}_positive"] = (found["hits"] / found["relevant"]).mean()
            if k in [100, 500]:
                oracle = np.array(
                    [discounts[min(int(value), 10)] for value in found["hits"]]
                ) / np.array([discounts[min(int(value), 10)] for value in found["relevant"]])
                record[f"oracle_ndcg_10_at_{k}_positive"] = float(oracle.mean())
                record[f"positive_groups_at_{k}"] = found.filter(pl.col("hits") > 0).height
        records.append(record)
        print(json.dumps(record), flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/research.toml"))
    parser.add_argument("--days", type=int, nargs="+")
    parser.add_argument("--methods", nargs="+", default=SOURCES, choices=SOURCES)
    args = parser.parse_args()
    config = ResearchConfig.load(args.config)
    freeze(config, "retrieval")
    data = Data(config)
    classic = replace(ClassicConfig.load(Path(config.classic_config)), output_dir=config.output_dir)
    records = []
    for day in args.days or [*data.protocol.validation_days, *data.protocol.test_days]:
        print(f"Retrieval day={day}", flush=True)
        predict_day(data, classic, day, args.methods)
        available = [
            name for name in SOURCES if (data.output / str(day) / f"{name}.complete.json").exists()
        ]
        available += unions(data.output / str(day), config.rrf_offset)
        records.extend(measure(data, day, available))
        pl.DataFrame(records, infer_schema_length=None).write_csv(
            data.output / "retrieval_comparison.csv"
        )


if __name__ == "__main__":
    main()
