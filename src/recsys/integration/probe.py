from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import polars as pl
from lightgbm import Booster

from recsys.baseline import rank_predictions
from recsys.baseline_data import FEATURE_SETS
from recsys.baselines.common import ClassicConfig
from recsys.benchmarks.data import features
from recsys.benchmarks.retrieval import SOURCES, predict_day
from recsys.expanded.config import ExpandedConfig, write_json
from recsys.expanded.pools import merge_sources
from recsys.expanded.probe import ProbeData, verify_top10
from recsys.expanded.resources import measure
from recsys.integration.data import KEYS, SOURCE_FEATURES, combine, memory_source
from recsys.integration.models import predict


def run(cfg: dict, specs: list[dict]) -> None:
    root = Path(cfg["output_dir"])
    exp = ExpandedConfig.load(Path(cfg["expanded_config"]))
    with measure(root / "probe", "load_probe") as loading:
        data = ProbeData(replace(exp, output_dir=str(root), probe_queries=cfg["probe_queries"]))
    cached = data.output / "routes.csv"
    old = pl.read_csv(cached) if cached.exists() else None
    pending = [spec for spec in specs if old is None or spec["name"] not in old["name"].to_list()]
    if not pending:
        return
    # Reuse the precomputed global interaction matrix, while regenerating actual source lists.
    classic = replace(
        ClassicConfig.load(Path(data.config.classic_config)), output_dir=str(data.legacy)
    )
    for label, methods in [("light_sources", SOURCES[:-1]), ("als_source", ["implicit_als"])]:
        if label == "als_source" and not any(s["family"] == "als" for s in specs):
            continue
        file = data.output / f"{label}.json"
        if not file.exists():
            with measure(
                data.output, label, scope="5000 actual requests, cached global aggregates"
            ) as cost:
                predict_day(data, classic, 0, methods)
            write_json(file, cost)
    with measure(data.output, "load_common_context") as common:
        q, t, _ = data.selected(0)
        data.context_events = data.history(0, q.select("user_id"))
        data.context_stats = data.item_stats(0)
    # Prove that the reused user history belongs to this exact deterministic sample.
    saved_q = pl.read_parquet(data.legacy / "0/scored_queries.parquet")
    columns = ["request_id", "user_id", "anchor_item_id"]
    if not saved_q.select(columns).sort("request_id").equals(q.select(columns).sort("request_id")):
        raise ValueError("Probe query sample changed")
    source_costs = {
        label: json.loads((data.output / f"{label}.json").read_text(encoding="utf-8"))["seconds"]
        for label in ["light_sources", "als_source"]
        if (data.output / f"{label}.json").exists()
    }
    source_peaks = {
        label: json.loads((data.output / f"{label}.json").read_text(encoding="utf-8"))[
            "peak_process_rss_bytes"
        ]
        for label in source_costs
    }
    frames = {
        name: pl.read_parquet(data.output / "0" / f"{name}.parquet")
        for name in SOURCES
        if (data.output / "0" / f"{name}.complete.json").exists()
    }
    pools = {}
    for family in {s["family"] for s in specs}:
        methods = SOURCES if family == "als" else SOURCES[:-1]
        with measure(data.output, "source_fusion", family=family) as fusion:
            pools[family] = merge_sources({k: frames[k] for k in methods}, offset=cfg["rrf_offset"])
            for source in ["fixed", "popularity"]:
                pool = pools[family]
                drop = [
                    c
                    for c in [f"source_{source}_rank", f"source_{source}_native"]
                    if c in pool.columns
                ]
                pools[family] = pool.drop(drop).join(
                    frames[source].select(
                        *KEYS,
                        pl.col("rank").alias(f"source_{source}_rank"),
                        (pl.col("source") == "model")
                        .cast(pl.Int8)
                        .alias(f"source_{source}_native"),
                    ),
                    on=KEYS,
                    how="left",
                )
        write_json(data.output / f"fusion_{family}.json", fusion)
    with measure(data.output, "memory_retrieval") as memory_cost:
        memory = memory_source(data.context_events, q, data.catalog, 0, cfg)
    rows = []
    for repeat in range(cfg["probe_repeats"]):
        sequence = pending if repeat == 0 else list(reversed(pending))
        for spec in sequence:
            with measure(data.output, "batch_merge", model=spec["name"], repeat=repeat) as merging:
                pool = combine(
                    pools[spec["family"]],
                    memory,
                    enabled=spec["memory"],
                    limit=500 if spec.get("cascade") else spec["limit"],
                    offset=cfg["rrf_offset"],
                )
            selector_seconds = 0.0
            if spec.get("cascade"):
                with measure(
                    data.output, "batch_selector", model=spec["name"], repeat=repeat
                ) as choosing:
                    directory = root / "models" / spec["selector_name"]
                    selector = Booster(model_file=str(directory / "model.txt"))
                    info = json.loads((directory / "model.json").read_text(encoding="utf-8"))
                    cheap = pool.select(
                        *KEYS,
                        pl.col("score").alias("retrieval_score"),
                        *SOURCE_FEATURES,
                        "memory_strength",
                    )
                    chosen = rank_predictions(cheap, predict(selector, cheap, info, cfg["threads"]))
                    pool = pool.drop("rank").join(
                        chosen.filter(pl.col("rank") <= 100).select(*KEYS, "rank"), on=KEYS
                    )
                selector_seconds = choosing["seconds"]
            with measure(
                data.output, "batch_features", model=spec["name"], repeat=repeat
            ) as assembling:
                frame = features(
                    pool, q, t, data.context_stats, data.context_events, data.catalog, 0
                )
                frame = frame.select(*KEYS, "retrieval_score", *FEATURE_SETS["no_week"]).join(
                    pool.select(*KEYS, *SOURCE_FEATURES, "memory_strength"), on=KEYS
                )
            with measure(data.output, "batch_rank", model=spec["name"], repeat=repeat) as scoring:
                directory = root / "models" / spec["name"]
                model = Booster(model_file=str(directory / "model.txt"))
                info = json.loads((directory / "model.json").read_text(encoding="utf-8"))
                scores = predict(model, frame, info, cfg["threads"])
            with measure(data.output, "batch_top10", model=spec["name"], repeat=repeat) as post:
                top = rank_predictions(frame, scores).filter(pl.col("rank") <= 10)
            verified = verify_top10(data, top)
            if repeat == 0:
                top.write_parquet(data.output / f"{spec['name']}_top10.parquet")
            source_seconds = source_costs["light_sources"] + (
                source_costs.get("als_source", 0.0) if spec["family"] == "als" else 0.0
            )
            memory_seconds = memory_cost["seconds"] if spec["memory"] else 0.0
            fusion = json.loads(
                (data.output / f"fusion_{spec['family']}.json").read_text(encoding="utf-8")
            )
            merge_seconds = merging["seconds"] + fusion["seconds"]
            common_seconds = loading["seconds"] + common["seconds"]
            total = (
                common_seconds
                + source_seconds
                + memory_seconds
                + merge_seconds
                + selector_seconds
                + assembling["seconds"]
                + scoring["seconds"]
                + post["seconds"]
            )
            rows.append(
                {
                    "name": spec["name"],
                    "repeat": repeat,
                    "queries": verified["queries"],
                    "candidate_rows": frame.height,
                    "common_seconds": common_seconds,
                    "source_seconds": source_seconds,
                    "memory_seconds": memory_seconds,
                    "merge_seconds": merge_seconds,
                    "selector_seconds": selector_seconds,
                    "feature_seconds": assembling["seconds"],
                    "rank_seconds": scoring["seconds"],
                    "post_seconds": post["seconds"],
                    "batch_total_seconds": total,
                    "after_source_lists_seconds": merge_seconds
                    + selector_seconds
                    + assembling["seconds"]
                    + scoring["seconds"]
                    + post["seconds"],
                    "peak_process_rss_bytes": max(
                        [
                            stage["peak_process_rss_bytes"]
                            for stage in [
                                loading,
                                common,
                                memory_cost,
                                merging,
                                assembling,
                                scoring,
                                post,
                            ]
                        ]
                        + [source_peaks["light_sources"]]
                        + ([source_peaks["als_source"]] if spec["family"] == "als" else [])
                    ),
                    "scope": "5000 actual requests; regenerated sources; cached global inputs",
                }
            )
            print(f"Probe {spec['name']}, repeat={repeat}, batch={total:.1f}s", flush=True)
    result = pl.DataFrame(rows)
    if old is not None:
        result = pl.concat([old, result], how="vertical_relaxed")
    result.write_csv(cached)
    write_json(
        data.output / "scope.json",
        {
            "queries": cfg["probe_queries"],
            "source_generation_measured_once_per_family": True,
            "source_reused_in_route_totals": True,
            "global_matrix_and_statistics_precomputed": True,
            "source_generation_includes_graph_and_als_fitting": True,
            "online_latency_measured": False,
            "batch_totals_are_composed_stage_measurements": True,
        },
    )
