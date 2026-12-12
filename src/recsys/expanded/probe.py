from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from lightgbm import Booster

from recsys.baseline import rank_predictions
from recsys.baseline_data import FEATURE_SETS
from recsys.baselines.common import ClassicConfig
from recsys.benchmarks.fusion import materialize
from recsys.benchmarks.retrieval import SOURCES, predict_day
from recsys.benchmarks.source_features import register
from recsys.benchmarks.training import cat_pool
from recsys.expanded.cascade import selected_pool
from recsys.expanded.config import ExpandedConfig, freeze, write_json
from recsys.expanded.data import ExpandedData
from recsys.expanded.models import ModelSpec, light_frame, predict
from recsys.expanded.pools import assemble_features, prepare_pool
from recsys.expanded.resources import measure


class ProbeData(ExpandedData):
    def __init__(self, config: ExpandedConfig) -> None:
        super().__init__(replace(config, output_dir=str(Path(config.output_dir) / "probe")))
        self.legacy = self.legacy / "performance"
        self.context_events: pl.DataFrame | None = None
        self.context_stats: pl.DataFrame | None = None
        self.context_queries: tuple[pl.DataFrame, pl.DataFrame, int] | None = None

    def selected(
        self, day: int, *, all_queries: bool = False
    ) -> tuple[pl.DataFrame, pl.DataFrame, int]:
        del all_queries
        if day != 0:
            raise ValueError("The replay probe uses actual requests at zero")
        if self.context_queries is not None:
            return self.context_queries
        original = pl.read_parquet(self.raw / "requests_extra.parquet")
        chosen = (
            original.with_columns(pl.col("request_id").hash(seed=self.config.seed).alias("order"))
            .sort("order")
            .head(self.expanded.probe_queries)
            .drop("order")
        )
        queries = chosen.join(
            self.catalog.rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"}),
            on="anchor_item_id",
        ).with_columns(pl.lit(0).alias("cutoff_day"))
        if queries.height != chosen.height:
            raise ValueError("An actual request anchor is absent from the current catalog")
        targets = pl.DataFrame(
            schema={"request_id": pl.String, "item_id": self.catalog.schema["item_id"]}
        )
        self.context_queries = queries, targets, original.height
        return self.context_queries

    def history(self, day: int, users: pl.DataFrame) -> pl.DataFrame:
        return (
            self.context_events if self.context_events is not None else super().history(day, users)
        )

    def item_stats(self, day: int) -> pl.DataFrame:
        return self.context_stats if self.context_stats is not None else super().item_stats(day)


def baseline_pool(data: ProbeData) -> pl.DataFrame:
    materialize(data, 0)
    result = pl.read_parquet(data.output / "0/weighted_p2_f1.parquet")
    for source in ["fixed", "personalized", "covisitation"]:
        frame = pl.read_parquet(data.output / "0" / f"{source}.parquet")
        expressions = ["request_id", "item_id", pl.col("rank").alias(f"source_{source}_rank")]
        if source != "fixed":
            expressions.append(
                (pl.col("source") == "model").cast(pl.Int8).alias(f"source_{source}_native")
            )
        result = result.join(frame.select(expressions), on=["request_id", "item_id"], how="left")
    return result.with_columns(
        pl.col(
            "source_fixed_rank", "source_personalized_rank", "source_covisitation_rank"
        ).fill_null(101),
        pl.col("source_personalized_native", "source_covisitation_native").fill_null(0),
        pl.lit(101).alias("source_implicit_als_rank"),
        pl.lit(0).alias("source_implicit_als_native"),
    )


def verify_top10(data: ProbeData, ranked: pl.DataFrame) -> dict[str, int]:
    queries, _, _ = data.selected(0)
    counts = ranked.group_by("request_id").len()
    if counts.height != queries.height or counts["len"].min() != 10 or counts["len"].max() != 10:
        raise ValueError("Inference probe did not return ten results for every request")
    if ranked.select("request_id", "item_id").is_duplicated().any():
        raise ValueError("Duplicate recommendation")
    checked = ranked.join(data.catalog, on="item_id", how="left").join(
        queries.select(
            "request_id",
            "user_id",
            "anchor_item_id",
            pl.col("microcat_id").alias("anchor_microcat"),
            pl.col("region_id").alias("anchor_region"),
        ),
        on="request_id",
    )
    if checked.filter(
        (pl.col("item_id") == pl.col("anchor_item_id"))
        | pl.col("microcat_id").is_null()
        | pl.col("region_id").is_null()
        | (pl.col("microcat_id") != pl.col("anchor_microcat"))
        | (pl.col("region_id") != pl.col("anchor_region"))
    ).height:
        raise ValueError("Invalid anchor or market in inference output")
    contacts = data.first_contacts.filter(pl.col("first_contact_us") <= 0).select(
        "user_id", "item_id"
    )
    if checked.join(contacts, on=["user_id", "item_id"], how="inner").height:
        raise ValueError("A previously contacted item was recommended")
    return {"queries": queries.height, "rows": ranked.height}


def run(config: ExpandedConfig) -> None:
    freeze(
        config, "probe", ["__init__", "resources", "data", "pools", "models", "cascade", "probe"]
    )
    root = Path(config.output_dir)
    if (root / "probe/complete.json").exists():
        return
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    decision = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    family = plan["selected_family"]
    data = ProbeData(config)
    classic = replace(
        ClassicConfig.load(Path(data.config.classic_config)), output_dir=str(data.output)
    )
    source_costs = []
    for name, methods in [("light_sources", SOURCES[:-1]), ("als_source", ["implicit_als"])]:
        if name == "als_source" and family != "als":
            continue
        pending = [
            method
            for method in methods
            if not (data.output / "0" / f"{method}.complete.json").exists()
        ]
        saved = data.output / f"{name}.json"
        if saved.exists():
            source_costs.append(json.loads(saved.read_text(encoding="utf-8")))
            continue
        with measure(
            data.output,
            name,
            cache_hit=not bool(pending),
            scope="5000 real requests, cached global statistics and history",
        ) as resource:
            predict_day(data, classic, 0, methods)
        write_json(saved, resource)
        source_costs.append(resource)
    for source in SOURCES:
        file = data.output / "0" / f"{source}.complete.json"
        if file.exists():
            info = json.loads(file.read_text(encoding="utf-8"))
            info["scope"] = "deterministic real requests_extra sample at zero, no target selection"
            write_json(file, info)
    with measure(data.output, "load_common_context") as context_cost:
        q, _, population = data.selected(0)
        data.context_events = data.history(0, q.select("user_id"))
        data.context_stats = data.item_stats(0)
    pool = pl.read_parquet(prepare_pool(data, 0, family))
    weighted = baseline_pool(data)
    pools = {"baseline": weighted, "light": pl.read_parquet(prepare_pool(data, 0, "light"))}
    pools[family] = pool
    selector_dir = root / "models" / f"{family}_selector_final"
    selector = Booster(model_file=str(selector_dir / "model.txt"))
    selector_info = json.loads((selector_dir / "model.json").read_text(encoding="utf-8"))
    rows = []
    routes = {f"{family}_matched_500", f"{family}_cascade_100", "baseline_direct_100"}
    if decision["origin"] == "expanded":
        routes.add(decision["chosen"])
    specs = [ModelSpec(**spec) for spec in plan["models"] if spec["name"] in routes]
    # Frozen reference lives alongside the raw cached sources, independent of the new output path.
    baseline_directory = (
        data.legacy.parent / "models/weighted_p2_f1_sources_classifier_source_signals"
    )
    baseline_metadata = json.loads((baseline_directory / "model.json").read_text(encoding="utf-8"))
    old_model = CatBoostClassifier()
    old_model.load_model(str(baseline_directory / "model.cbm"))
    register()
    for repeat in range(2):
        sequence = specs if repeat == 0 else list(reversed(specs))
        for spec in sequence:
            directory = root / "models" / spec.name
            model = Booster(model_file=str(directory / "model.txt"))
            metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
            raw = pools[spec.family]
            selector_seconds = 0.0
            if spec.feature_tag:
                with measure(
                    data.output, "probe_selector", model=spec.name, repeat=repeat
                ) as selector_cost:
                    lightweight = light_frame(data, 0, family)
                    selected = rank_predictions(
                        lightweight,
                        predict(selector, lightweight, selector_info, data.config.threads),
                    ).filter(pl.col("rank") <= 100)
                    raw = selected_pool(pool, selected)
                selector_seconds = selector_cost["seconds"]
            else:
                raw = raw.filter(pl.col("rank") <= spec.limit)
            with measure(
                data.output, "probe_features", model=spec.name, repeat=repeat, rows=raw.height
            ) as feature_cost:
                frame = assemble_features(data, 0, raw)
            with measure(
                data.output, "probe_score", model=spec.name, repeat=repeat, rows=frame.height
            ) as score_cost:
                scores = predict(model, frame, metadata, data.config.threads)
            with measure(
                data.output, "probe_sort_and_filter", model=spec.name, repeat=repeat
            ) as post_cost:
                top = rank_predictions(frame, scores).filter(pl.col("rank") <= 10)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite model scores")
            verified = verify_top10(data, top)
            if repeat == 0:
                top.write_parquet(data.output / f"{spec.name}_top10.parquet")
            rows.append(
                {
                    "name": spec.name,
                    "repeat": repeat,
                    "sample_queries": verified["queries"],
                    "candidate_rows": frame.height,
                    "selector_seconds": selector_seconds,
                    "feature_seconds": feature_cost["seconds"],
                    "score_seconds": score_cost["seconds"],
                    "post_seconds": post_cost["seconds"],
                    "after_retrieval_seconds": selector_seconds
                    + feature_cost["seconds"]
                    + score_cost["seconds"]
                    + post_cost["seconds"],
                    "peak_process_rss_bytes": max(
                        feature_cost["peak_process_rss_bytes"],
                        score_cost["peak_process_rss_bytes"],
                        post_cost["peak_process_rss_bytes"],
                    ),
                    "scope": "5000-query replay, cached candidates, preloaded common context",
                }
            )
        with measure(data.output, "probe_frozen_baseline", repeat=repeat) as cost:
            frame = assemble_features(data, 0, weighted)
            scores = old_model.predict(
                cat_pool(
                    frame,
                    FEATURE_SETS[baseline_metadata["specification"]["features"]],
                    grouped=False,
                ),
                prediction_type="RawFormulaVal",
                thread_count=data.config.threads,
            )
            top = rank_predictions(frame, scores).filter(pl.col("rank") <= 10)
        verify_top10(data, top)
        rows.append(
            {
                "name": "frozen_catboost",
                "repeat": repeat,
                "sample_queries": q.height,
                "candidate_rows": frame.height,
                "selector_seconds": 0.0,
                "feature_seconds": None,
                "score_seconds": None,
                "post_seconds": None,
                "after_retrieval_seconds": cost["seconds"],
                "peak_process_rss_bytes": cost["peak_process_rss_bytes"],
                "scope": "5000-query replay, total feature+score+sort measured together",
            }
        )
    pl.DataFrame(rows, infer_schema_length=None).write_csv(root / "probe_timings.csv")
    write_json(
        data.output / "complete.json",
        {
            "complete": True,
            "sample_queries": q.height,
            "population": population,
            "source_costs": source_costs,
            "common_context_cost": context_cost,
            "scope": "batch replay, two counterbalanced repetitions, no online latency estimate",
            "history_and_item_statistics": "as-of-zero caches from the frozen baseline",
            "all_routes_have_ten_unique_eligible_items": True,
        },
    )
