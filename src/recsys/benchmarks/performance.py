from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker
from lightgbm import Booster

from recsys.baseline import rank_predictions
from recsys.baseline_data import FEATURE_SETS
from recsys.baselines.common import ClassicConfig
from recsys.benchmarks.data import Data, ResearchConfig, freeze
from recsys.benchmarks.diagnostics import native_unions
from recsys.benchmarks.fusion import materialize
from recsys.benchmarks.retrieval import predict_day, unions
from recsys.benchmarks.source_features import augment, register
from recsys.benchmarks.training import cat_pool, lightgbm_values, prepare_day


class RequestData(Data):
    def selected(
        self, day: int, *, all_queries: bool = False
    ) -> tuple[pl.DataFrame, pl.DataFrame, int]:
        del all_queries
        if day != 0:
            raise ValueError("Performance probe uses the supplied inference requests at zero")
        all_requests = pl.read_parquet(self.raw / "requests_extra.parquet")
        chosen = (
            all_requests.with_columns(
                pl.col("request_id").hash(seed=self.config.seed).alias("order")
            )
            .sort("order")
            .head(5000)
            .drop("order")
        )
        queries = chosen.join(
            self.catalog.rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"}),
            on="anchor_item_id",
        ).with_columns(pl.lit(0).alias("cutoff_day"))
        targets = pl.DataFrame(
            schema={"request_id": pl.String, "item_id": self.catalog.schema["item_id"]}
        )
        return queries, targets, all_requests.height


def run(config: ResearchConfig) -> None:
    root = Path(config.output_dir)
    selected = json.loads((root / "selected_model.json").read_text())
    name = selected["name"]
    model_dir = root / "models" / name
    metadata = json.loads((model_dir / "model.json").read_text())
    specification = metadata["specification"]
    tagged_pool = selected["pool"]
    pool = tagged_pool.removesuffix("_sources")
    probe_config = replace(config, output_dir=str(root / "performance"))
    freeze(probe_config, "performance")
    overall_started = perf_counter()
    data = RequestData(probe_config)
    data_loading_seconds = perf_counter() - overall_started
    started = perf_counter()
    if pool != "fixed":
        classic = replace(
            ClassicConfig.load(Path(config.classic_config)), output_dir=probe_config.output_dir
        )
        methods = ["fixed", "personalized", "covisitation", "popularity"]
        if "all" in pool or pool == "implicit_als":
            methods.append("implicit_als")
        predict_day(data, classic, 0, methods)
        if pool.startswith("weighted_"):
            materialize(data, 0)
        elif pool.startswith("union_"):
            unions(data.output / "0", data.config.rrf_offset)
            native_unions(data, 0)
    prepare_day(data, 0, pool)
    if tagged_pool.endswith("_sources"):
        # Augment only the actual inference day, using the same source definitions.
        data.protocol = replace(data.protocol, train_days=[], validation_days=[], test_days=[0])
        register()
        augment(data, pool)
    frame = pl.read_parquet(data.output / "0" / f"features_{tagged_pool}.parquet")
    preparation_seconds = perf_counter() - started
    columns = FEATURE_SETS[specification["features"]]
    loading_started = perf_counter()
    if specification["kind"] == "lightgbm":
        model = Booster(model_file=str(model_dir / "model.txt"))
        model_loading_seconds = perf_counter() - loading_started
        before = perf_counter()
        scores = model.predict(
            lightgbm_values(frame, columns, metadata["details"]["categories"]),
            num_threads=config.threads,
        )
    else:
        model = CatBoostClassifier() if specification["kind"] == "classifier" else CatBoostRanker()
        model.load_model(str(model_dir / "model.cbm"))
        model_loading_seconds = perf_counter() - loading_started
        before = perf_counter()
        input_pool = cat_pool(frame, columns, grouped=False)
        scores = (
            model.predict(input_pool, prediction_type="RawFormulaVal", thread_count=config.threads)
            if specification["kind"] == "classifier"
            else model.predict(input_pool, thread_count=config.threads)
        )
    scoring_seconds = perf_counter() - before
    sorting_started = perf_counter()
    top10 = rank_predictions(frame, scores).filter(pl.col("rank") <= 10)
    top10.write_parquet(data.output / "sample_top10.parquet")
    sorting_and_writing_seconds = perf_counter() - sorting_started
    summary = {
        "model": name,
        "pool": pool,
        "source_file": "requests_extra.parquet",
        "population": 539098,
        "sample_queries": frame["request_id"].n_unique(),
        "candidate_rows": frame.height,
        "data_loading_seconds": data_loading_seconds,
        "preparation_seconds": preparation_seconds,
        "model_loading_seconds": model_loading_seconds,
        "model_scoring_seconds": scoring_seconds,
        "sorting_and_writing_seconds": sorting_and_writing_seconds,
        "total_seconds": perf_counter() - overall_started,
        "model_scoring_threads": config.threads,
        "scope": "deterministic 5000-query batch; not a measured full-file runtime",
    }
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite inference scores")
    (data.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run(ResearchConfig.load(Path("configs/experiments/research.toml")))
