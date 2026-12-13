"""Measure complete single-request inference with shared market indexes in RAM."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import polars as pl
import psutil

from recsys.als_features.factors import frame
from recsys.baseline_data import BaselineConfig, dataset_manifest
from recsys.baselines.common import (
    ClassicConfig,
    complete_ranking,
    prepare_interactions,
    top_indices,
)
from recsys.baselines.covisitation.model import fit_neighbors, score_seeds
from recsys.baselines.implicit_als.model import fit_market, score_user
from recsys.baselines.personalized.model import make_profiles
from recsys.baselines.popularity.model import Popularity
from recsys.benchmarks.data import fixed_candidates, pair_stats
from recsys.benchmarks.retrieval import SCHEMA
from recsys.integration.data import load_config, memory_source
from recsys.serving.model import Profile, fuse_sources, make_features


def percentiles(values: list[float]) -> dict:
    return {f"p{p}_ms": float(np.percentile(values, p) * 1000) for p in (50, 95, 99)}


class Market:
    def __init__(
        self,
        catalog: pl.DataFrame,
        interactions: pl.DataFrame,
        seeds: np.ndarray,
        classic: ClassicConfig,
        market: int,
    ) -> None:
        self.catalog = catalog
        self.popularity = Popularity(catalog, interactions, 0)
        self.graph = (
            fit_neighbors(interactions, self.popularity.item_ids, seeds, classic, 0)
            if interactions.height
            else {}
        )
        self.fitted = fit_market(interactions, 0, classic) if interactions.height else None
        if self.fitted:
            users, items, model = self.fitted
            self.users = frame(market, users, model.user_factors, "user")
            self.items = frame(market, items, model.item_factors, "item")
        else:
            self.users = frame(
                market,
                np.array([], dtype=np.int64),
                np.empty((0, classic.als_factors), dtype=np.float32),
                "user",
            )
            self.items = frame(
                market,
                np.array([], dtype=np.int64),
                np.empty((0, classic.als_factors), dtype=np.float32),
                "item",
            )


def request(
    query: pl.DataFrame,
    anchors: dict,
    histories: dict,
    contacts: dict,
    markets: dict,
    mapping: pl.DataFrame,
    stats: pl.DataFrame,
    classic: ClassicConfig,
    profile: Profile,
    details: dict | None = None,
) -> tuple[dict, list[int]]:
    started = perf_counter()
    incoming = query.row(0, named=True)
    row = {
        name: incoming[name]
        for name in ("request_id", "user_id", "anchor_item_id", "anchor_view_offset_us")
    }
    row.update(anchors[row["anchor_item_id"]])
    query = pl.DataFrame([row], schema=query.schema)
    market = markets[(row["microcat_id"], row["region_id"])]
    events = histories.get((row["user_id"],), next(iter(histories.values())).clear())
    contacted = contacts.get(row["user_id"], set())
    contact_frame = pl.DataFrame(
        {"user_id": [row["user_id"]] * len(contacted), "item_id": sorted(contacted)},
        schema={"user_id": events.schema["user_id"], "item_id": pl.Int64},
    )
    after_history = perf_counter()
    profiles = make_profiles(events, query, mapping, 0, classic)
    fallback_scores = market.popularity.scores(row["anchor_location_id"])
    chosen = top_indices(market.popularity.item_ids, fallback_scores, 101 + len(contacted), set())
    fallback_ids, fallback_scores = market.popularity.item_ids[chosen], fallback_scores[chosen]
    fixed = fixed_candidates(query, market.catalog, stats, pair_stats(events), contact_frame)
    sources = {
        "fixed": fixed.select(list(SCHEMA)[:-1])
        .with_columns(pl.lit("model").alias("source"))
        .cast(SCHEMA)
    }
    for name in ("popularity", "covisitation", "personalized", "implicit_als"):
        if name == "popularity":
            ids, scores = fallback_ids, fallback_scores
        elif name == "implicit_als":
            ids, scores = (
                score_user(row["user_id"], *market.fitted, market.popularity.item_ids)
                if market.fitted
                else (np.array([], dtype=np.int64), np.array([], dtype=np.float32))
            )
        else:
            seeds = (
                [(row["anchor_item_id"], 1.0)]
                if name == "covisitation"
                else profiles[row["request_id"]]
            )
            ids, scores = score_seeds(seeds, market.graph)
        records = complete_ranking(row, ids, scores, fallback_ids, fallback_scores, contacted, 100)
        sources[name] = (
            pl.DataFrame(records, schema=SCHEMA) if records else pl.DataFrame(schema=SCHEMA)
        )
    memory = memory_source(events, query, market.catalog, 0, load_config())
    pool = fuse_sources(sources, memory)
    after_retrieval = perf_counter()
    values = make_features(
        query, pool, events, stats, market.catalog, 0, mapping, market.users, market.items
    )
    after_features = perf_counter()
    scores = profile.score(values, threads=2)
    after_score = perf_counter()
    ids = values["item_id"].to_numpy()
    selected = top_indices(ids, scores, 10, contacted | {row["anchor_item_id"]})
    output = [int(i) for i in ids[selected]]
    allowed = set(market.catalog["item_id"].to_list())
    if (
        len(set(output)) != len(output)
        or not set(output) <= allowed
        or set(output) & (contacted | {row["anchor_item_id"]})
    ):
        raise ValueError("Invalid hot response")
    payload = json.dumps({"request_id": row["request_id"], "item_ids": output})
    finished = perf_counter()
    if details is not None:
        details.update(
            {
                "pool": pool,
                "features": values.with_columns(pl.Series("prediction", scores)),
                **sources,
            }
        )
    return {
        "history": after_history - started,
        "retrieval": after_retrieval - after_history,
        "features": after_features - after_retrieval,
        "score": after_score - after_features,
        "filter_serialize": finished - after_score,
        "total": finished - started,
        "candidates": pool.height,
        "bytes": len(payload),
    }, output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/submission-v2"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/public_dataset"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hot-inference-v2"))
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--request-id", help="diagnose one request and save its source and feature tables"
    )
    args = parser.parse_args()
    if min(args.requests, args.repeats) < 1:
        parser.error("requests and repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    before = perf_counter()
    profile = Profile(Path("configs/profiles/quality.toml"))
    classic = ClassicConfig.load(Path("configs/experiments/classic.toml"))
    queries = pl.read_parquet(args.root / "context/queries.parquet").sort("request_id")
    queries = (
        queries.filter(pl.col("request_id") == args.request_id)
        if args.request_id
        else queries.sample(n=args.requests, seed=42, shuffle=True)
    )
    mapping = (
        queries.select("microcat_id", "region_id")
        .unique()
        .sort("microcat_id", "region_id")
        .with_row_index("market_id")
    )
    queries = queries.join(mapping, on=["microcat_id", "region_id"])
    anchors = {
        row["anchor_item_id"]: {
            name: row[name]
            for name in (
                "microcat_id",
                "region_id",
                "anchor_location_id",
                "market_id",
                "cutoff_day",
            )
        }
        for row in queries.unique("anchor_item_id").iter_rows(named=True)
    }
    catalog = (
        pl.scan_parquet(args.data_dir / "catalog.parquet")
        .join(mapping.lazy(), on=["microcat_id", "region_id"])
        .collect()
    )
    history = (
        pl.scan_parquet(args.root / "context/history.parquet")
        .join(queries.select("user_id").unique().lazy(), on="user_id", how="semi")
        .collect()
    )
    histories = history.partition_by("user_id", as_dict=True)
    contact_data = pl.read_parquet(args.root / "context/contacts.parquet")
    contacts = {
        r["user_id"]: set(r["item_id"])
        for r in contact_data.group_by("user_id").agg("item_id").iter_rows(named=True)
    }
    stats = (
        pl.scan_parquet(args.root / "sources/item_stats/0.parquet")
        .join(catalog.select("item_id").lazy(), on="item_id", how="semi")
        .collect()
    )
    protocol = BaselineConfig.load(Path("configs/experiments/baseline.toml"))
    interactions = prepare_interactions(classic, protocol, 0, mapping, dataset_manifest(protocol))
    market_states = {}
    for key, group in queries.partition_by(["microcat_id", "region_id"], as_dict=True).items():
        market_id = group["market_id"][0]
        events = history.join(group.select("user_id").unique(), on="user_id", how="semi")
        profiles = make_profiles(events, group, mapping, 0, classic)
        seeds = np.asarray(
            sorted({i for values in profiles.values() for i, _ in values}), dtype=np.int64
        )
        market_states[key] = Market(
            catalog.filter(pl.col("market_id") == market_id),
            interactions.filter(pl.col("market_id") == market_id),
            seeds,
            classic,
            market_id,
        )
        print(f"Prepared {len(market_states)}/{mapping.height} markets", flush=True)
    preparation = perf_counter() - before
    (args.output / "setup.json").write_text(
        json.dumps(
            {
                "requests": queries.height,
                "markets": mapping.height,
                "preparation_seconds": preparation,
                "rss_after_setup_bytes": psutil.Process().memory_info().rss,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rows = []
    outputs = {}
    for repeat in range(args.repeats + 1):
        for query in queries.iter_slices(1):
            details = {} if args.request_id and repeat == 0 else None
            result, ids = request(
                query,
                anchors,
                histories,
                contacts,
                market_states,
                mapping,
                stats,
                classic,
                profile,
                details,
            )
            if details is not None:
                for name, table in details.items():
                    table.write_parquet(args.output / f"debug_{name}.parquet")
            rid = query["request_id"][0]
            if rid in outputs and outputs[rid] != ids:
                raise ValueError("Unstable hot response")
            outputs[rid] = ids
            rows.append({"request_id": rid, "repeat": repeat, **result})
        print(f"Completed request pass {repeat}", flush=True)
    pl.DataFrame(rows).write_parquet(args.output / "requests.parquet")
    responses = pl.DataFrame(
        {
            "request_id": list(outputs),
            "item_ids": [" ".join(map(str, ids)) for ids in outputs.values()],
        }
    )
    responses.write_csv(args.output / "responses.csv")
    reference = args.root / "answer.csv"
    matches = None
    mismatch_count = None
    set_mismatches = None
    if reference.exists():
        expected = pl.read_csv(reference, infer_schema_length=0).rename({"item_ids": "expected"})
        compared = responses.join(expected, on="request_id", how="left", validate="1:1")
        mismatch_count = compared.filter(
            pl.col("expected").is_null() | (pl.col("item_ids") != pl.col("expected"))
        ).height
        matches = mismatch_count == 0
        set_mismatches = sum(
            set(row["item_ids"].split()) != set((row["expected"] or "").split())
            for row in compared.iter_rows(named=True)
        )
        if not matches:
            compared.write_csv(args.output / "batch_comparison.csv")
    measured = [r for r in rows if r["repeat"] > 0]
    result = {
        "scope": (
            "in-process sequential single-request pipeline, shared indexes in RAM, "
            "no HTTP/network or queue"
        ),
        "sample_seed": 42,
        "requests": queries.height,
        "markets": mapping.height,
        "repeats": args.repeats,
        "threads": 2,
        "preparation_seconds": preparation,
        "rss_after_bytes": psutil.Process().memory_info().rss,
        "stages": {
            name: percentiles([r[name] for r in measured])
            for name in ("history", "retrieval", "features", "score", "filter_serialize", "total")
        },
        "first_pass": percentiles([r["total"] for r in rows if r["repeat"] == 0]),
        "eligibility_violations": 0,
        "repeat_identical": True,
        "batch_top10_identical": matches,
        "batch_order_mismatches": mismatch_count,
        "batch_item_set_mismatches": set_mismatches,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
