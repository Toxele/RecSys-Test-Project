from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from recsys.baseline import rank_predictions
from recsys.benchmarks.retrieval import SOURCES
from recsys.expanded.config import write_json
from recsys.integration.data import load_config, memory_source
from recsys.metrics import query_metrics, summarize_metrics
from recsys.serving.model import Profile, fuse_sources, make_features


def score_batches(profile: Profile, data: pl.DataFrame, batch_rows: int = 100000) -> np.ndarray:
    return np.concatenate([profile.score(part) for part in data.iter_slices(batch_rows)])


def validate(profile: Profile, root: Path) -> None:
    if (root / "quality_metrics.json").exists():
        replay(profile, root)
        return
    catalog = pl.read_parquet("dataset/public_dataset/catalog.parquet")
    pieces = []
    for day in [-4, -3]:
        legacy = Path("artifacts/research-v1") / str(day)
        factors = Path("artifacts/full-als-v1") / str(day)
        integration = Path("artifacts/integration-v1") / str(day)
        q = pl.read_parquet(legacy / "scored_queries.parquet")
        expected_pool = pl.read_parquet(integration / "pool_als_1.parquet").filter(
            pl.col("rank") <= 300
        )
        events = pl.read_parquet(legacy / "user_history.parquet")
        sources = {}
        for name in SOURCES:
            candidates = [Path("artifacts/expanded-v1") / str(day), legacy]
            source = next(
                folder / f"{name}.parquet"
                for folder in candidates
                if (folder / f"{name}.complete.json").exists()
            )
            sources[name] = pl.read_parquet(source)
        pool = fuse_sources(sources, memory_source(events, q, catalog, day, load_config()))
        comparison = pool.join(
            expected_pool, on=["request_id", "item_id"], suffix="_old", validate="1:1"
        )
        if comparison.height != pool.height or comparison.height != expected_pool.height:
            raise ValueError("Serving source fusion changed validation candidates")
        if comparison.select(((pl.col("score") - pl.col("score_old")).abs() > 1e-12).any()).item():
            raise ValueError("Serving source fusion changed RRF scores")
        frame = make_features(
            q,
            pool,
            events,
            pl.read_parquet(Path("artifacts/research-v1/item_stats") / f"{day}.parquet"),
            catalog,
            day,
            pl.read_parquet(factors / "markets.parquet"),
            pl.read_parquet(factors / "users.parquet"),
            pl.read_parquet(factors / "items.parquet"),
        )
        scores = score_batches(profile, frame)
        ranked = rank_predictions(frame, scores)
        temporal = Path("artifacts/temporal-full-v2") / str(day)
        queries = pl.read_parquet(temporal / "queries.parquet")
        targets = pl.read_parquet(temporal / "targets.parquet")
        metrics = query_metrics(queries, targets, ranked)
        expected = pl.read_parquet(Path("artifacts/full-als-v1/model") / f"{day}_metrics.parquet")
        compared = metrics.join(expected, on="request_id", suffix="_reference", validate="1:1")
        if (
            compared.height != expected.height
            or compared.select(
                ((pl.col("ndcg_10") - pl.col("ndcg_10_reference")).abs() > 1e-12).any()
            ).item()
        ):
            raise ValueError("Serving path does not reproduce validation query metrics")
        destination = root / "validation" / str(day)
        destination.mkdir(exist_ok=True, parents=True)
        frame.write_parquet(destination / "features.parquet")
        ranked.write_parquet(destination / "scores.parquet")
        metrics.write_parquet(destination / "metrics.parquet")
        pieces.append(metrics)
        print(f"Serving validation reproduced day={day}", flush=True)
    result = summarize_metrics(pl.concat(pieces))
    if (
        abs(result["ndcg_10_positive"] - profile.release.validation["ranking"]["ndcg_10_positive"])
        > 1e-12
    ):
        raise ValueError("Profile validation metric differs")
    write_json(root / "validation.complete.json", result)


def replay(profile: Profile, root: Path) -> None:
    """Verify the final dated feature snapshots against the frozen model."""
    from recsys.serving.evaluation import ranking_metrics, summary

    pieces = []
    for day in [-4, -3]:
        folder = root / "validation" / str(day)
        data = pl.read_parquet(folder / "features.parquet")
        ranked = rank_predictions(data, score_batches(profile, data))
        temporal = Path("artifacts/temporal-full-v2") / str(day)
        metrics = ranking_metrics(
            pl.read_parquet(temporal / "queries.parquet"),
            pl.read_parquet(temporal / "targets.parquet"),
            ranked,
        )
        expected = pl.read_parquet(folder / "metrics.parquet")
        check = metrics.join(expected, on="request_id", suffix="_expected", validate="1:1")
        if (
            check.height != expected.height
            or check.select(
                ((pl.col("ndcg_10") - pl.col("ndcg_10_expected")).abs() > 1e-12).any()
            ).item()
        ):
            raise ValueError("Final validation replay changed per-query NDCG")
        pieces.append(metrics)
    result = summary(pl.concat(pieces))
    if (
        abs(result["ndcg_10_positive"] - profile.release.validation["ranking"]["ndcg_10_positive"])
        > 1e-12
    ):
        raise ValueError("Final profile validation metric differs")
    write_json(root / "validation.replay.json", result)
    print(f"Final validation reproduced: NDCG@10={result['ndcg_10_positive']:.9f}", flush=True)
