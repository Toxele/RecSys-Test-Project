from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import polars as pl

from recsys.als_features.factors import FEATURES, KEYS
from recsys.baseline_data import FEATURE_SETS
from recsys.expanded.config import write_json
from recsys.multiday.evaluate import add_source, base_pool, rank
from recsys.multiday.worker import run as source_worker
from recsys.representations.run import source_path

EXTRA = ["source_multiday_rank", "source_multiday_native", "source_multiday_score"]


def well_conditioned_cosine(
    old_item: float, new_item: float, old_anchor: float, new_anchor: float
) -> bool:
    """Diagnostic for snapshot comparison only; model features are unchanged."""
    floor = float(np.sqrt(np.finfo(np.float32).eps))
    return max(old_item, new_item) > floor and max(old_anchor, new_anchor) > floor


def config() -> dict:
    return tomllib.loads(
        Path("configs/experiments/multiday_rerank.toml").read_text(encoding="utf-8")
    )


def factor_config(cfg: dict) -> dict:
    return {
        "output_dir": str(Path(cfg["output_dir"]) / "factors"),
        "integration_dir": str(Path(cfg["output_dir"]) / "factor_inputs"),
        "candidate_limit": 300,
        "batch_rows": 100000,
        "score_check_atol": 0.0001,
        "score_check_rtol": 0.001,
    }


def prepare(day: int) -> None:
    cfg = config()
    if day not in cfg["train_days"] + cfg["validation_days"]:
        raise ValueError("Cutoff outside registered reranking schedule")
    root = Path(cfg["output_dir"])
    directory = root / str(day)
    directory.mkdir(exist_ok=True, parents=True)
    if (directory / "prepared.complete.json").exists():
        return
    source = Path(cfg["source_dir"]) / str(day) / f"{cfg['variant']}.parquet"
    if not source.exists() or not (source.parent / "sources.complete.json").exists():
        source_worker(day, variant=cfg["variant"], output_dir=root / "graphs", allow_training=True)
        source = root / "graphs" / str(day) / f"{cfg['variant']}.parquet"
    native = pl.read_parquet(source)
    base = base_pool(day)
    full = add_source(base, native, 60, 1000)
    updated = full.filter(pl.col("rank") <= 300)
    old = pl.read_parquet(
        Path("artifacts/integration-v1") / str(day) / "pool_als_1.parquet"
    ).filter(pl.col("rank") <= 300)
    reference = rank(old.select(KEYS).join(full.select(*KEYS, "score"), on=KEYS, validate="1:1"))
    # This rank records inclusion in either policy, not serving order of the union.
    union = (
        pl.concat([reference.select(*KEYS, "rank"), updated.select(*KEYS, "rank")])
        .group_by(KEYS)
        .agg(pl.col("rank").min())
    )
    factor_input = root / "factor_inputs" / str(day)
    factor_input.mkdir(exist_ok=True, parents=True)
    union.write_parquet(factor_input / "pool_als_1.parquet")
    write_json(
        factor_input / "scope.json",
        {"rank": "minimum rank across reference and updated Top-300", "rows": union.height},
    )
    features = union.select(KEYS)
    for name in ["fixed", "popularity", "covisitation", "personalized", "implicit_als"]:
        frame = pl.read_parquet(source_path(day, name)).select(
            *KEYS,
            pl.col("rank").alias(f"source_{name}_rank"),
            (pl.col("source") == "model").cast(pl.Int8).alias(f"source_{name}_native"),
        )
        features = features.join(frame, on=KEYS, how="left", validate="1:1").with_columns(
            pl.col(f"source_{name}_rank").fill_null(101),
            pl.col(f"source_{name}_native").fill_null(0),
        )
    memory = pl.read_parquet(Path("artifacts/integration-v1") / str(day) / "memory.parquet")
    features = features.join(
        memory.select(
            *KEYS,
            pl.col("memory_rank").alias("source_memory_rank"),
            pl.lit(1).cast(pl.Int8).alias("source_memory_native"),
            "memory_strength",
        ),
        on=KEYS,
        how="left",
        validate="1:1",
    ).with_columns(
        pl.col("source_memory_rank").fill_null(51),
        pl.col("source_memory_native").fill_null(0),
        pl.col("memory_strength").fill_null(0),
    )
    new_features = (
        features.select(KEYS)
        .join(
            native.select(
                *KEYS,
                pl.col("rank").alias(EXTRA[0]),
                pl.lit(1).cast(pl.Int8).alias(EXTRA[1]),
                pl.col("score").alias(EXTRA[2]),
            ),
            on=KEYS,
            how="left",
            validate="1:1",
        )
        .with_columns(pl.col(EXTRA[0]).fill_null(101), pl.col(EXTRA[1:]).fill_null(0))
    )
    new_features.write_parquet(directory / "multiday_features.parquet")
    for name, pool in [("reference", reference), ("updated", updated)]:
        pool.join(features, on=KEYS, validate="1:1").write_parquet(
            directory / f"{name}_pool.parquet"
        )
    old_lookup = (
        pl.scan_parquet(Path("artifacts/integration-v1") / str(day) / "lookup_als.parquet")
        .select(*KEYS, *FEATURE_SETS["no_week"])
        .join(union.select(KEYS).lazy(), on=KEYS, how="semi")
        .collect()
    )
    missing = union.select(KEYS).join(old_lookup.select(KEYS), on=KEYS, how="anti")
    if missing.height:
        from recsys.benchmarks.data import features as behavioral_features

        legacy = Path("artifacts/research-v1") / str(day)
        q = pl.read_parquet(legacy / "scored_queries.parquet")
        t = pl.read_parquet(legacy / "targets.parquet")
        events = pl.read_parquet(legacy / "user_history.parquet")
        stats = pl.read_parquet(Path("artifacts/research-v1/item_stats") / f"{day}.parquet")
        catalog = pl.read_parquet("dataset/public_dataset/catalog.parquet")
        fresh = behavioral_features(
            missing.with_columns(pl.lit(0.0).alias("score")), q, t, stats, events, catalog, day
        ).select(*KEYS, *FEATURE_SETS["no_week"])
        old_lookup = pl.concat([old_lookup, fresh], how="vertical_relaxed")
    if old_lookup.height != union.height or old_lookup.select(KEYS).is_duplicated().any():
        raise ValueError("Behavioral lookup changed candidate keys")
    old_lookup.write_parquet(directory / "behavior.parquet")
    write_json(
        directory / "prepared.complete.json",
        {
            "day": day,
            "union_rows": union.height,
            "new_behavior_rows": missing.height,
            "source_path": str(source),
        },
    )
    print(f"Prepared day={day}: union={union.height}, new behavior={missing.height}", flush=True)


def prepare_factors(day: int) -> None:
    from recsys.als_features.factors import prepare as factors
    from recsys.als_features.factors import prepare_features

    cfg = config()
    factors(factor_config(cfg), day)
    prepare_features(factor_config(cfg), day)
    root = Path(cfg["output_dir"])
    path = root / "factors" / str(day) / "reference_check.json"
    if path.exists():
        return
    fresh = pl.read_parquet(root / "factors" / str(day) / "features.parquet")
    old = pl.read_parquet(Path("artifacts/full-als-v1") / str(day) / "features.parquet")
    joined = old.join(fresh, on=KEYS, suffix="_new", validate="1:1")
    if joined.height != old.height:
        raise ValueError("Original candidate factors are not fully covered")
    errors = {
        name: joined.select((pl.col(name) - pl.col(f"{name}_new")).abs().max()).item()
        for name in FEATURES
    }
    if errors[FEATURES[0]] > 1e-4 or errors[FEATURES[2]] != 0:
        raise ValueError(f"Original factor values changed: {errors}")
    outliers = joined.with_columns(
        (pl.col(FEATURES[1]) - pl.col(FEATURES[1] + "_new")).abs().alias("cos_error")
    ).filter((pl.col("cos_error") > 1e-4) | (pl.col(FEATURES[3]) != pl.col(FEATURES[3] + "_new")))
    low_norm_changes = 0
    if outliers.height:
        legacy = Path("artifacts/full-als-v1") / str(day)
        q = pl.read_parquet(
            Path("artifacts/research-v1") / str(day) / "scored_queries.parquet"
        ).select("request_id", "anchor_item_id", "microcat_id", "region_id")
        outliers = outliers.join(q, on="request_id", validate="m:1").join(
            pl.read_parquet(legacy / "markets.parquet"),
            on=["microcat_id", "region_id"],
            validate="m:1",
        )
        ids = pl.concat(
            [
                outliers.select("market_id", "item_id"),
                outliers.select("market_id", pl.col("anchor_item_id").alias("item_id")),
            ],
            how="vertical_relaxed",
        ).unique()
        for label, folder in [("old", legacy), ("new", root / "factors" / str(day))]:
            items = (
                pl.scan_parquet(folder / "items.parquet")
                .join(ids.lazy(), on=["market_id", "item_id"], how="semi")
                .collect()
            )
            items = items.with_columns(
                pl.Series("norm", np.linalg.norm(items["factor"].to_numpy(), axis=1))
            ).select("market_id", "item_id", "norm")
            outliers = outliers.join(
                items.rename({"norm": f"{label}_item_norm"}),
                on=["market_id", "item_id"],
                how="left",
                validate="m:1",
            )
            outliers = outliers.join(
                items.rename({"item_id": "anchor_item_id", "norm": f"{label}_anchor_norm"}),
                on=["market_id", "anchor_item_id"],
                how="left",
                validate="m:1",
            )
        for row in outliers.iter_rows(named=True):
            if any(
                row[key] is None
                for key in ["old_item_norm", "new_item_norm", "old_anchor_norm", "new_anchor_norm"]
            ):
                raise ValueError("Factor ID membership changed between snapshots")
            if well_conditioned_cosine(
                row["old_item_norm"],
                row["new_item_norm"],
                row["old_anchor_norm"],
                row["new_anchor_norm"],
            ):
                raise ValueError(f"Cosine drift on well-conditioned vectors: {row['cos_error']}")
        low_norm_changes = outliers.height
        outliers.write_parquet(path.with_name("low_norm_cosine_drift.parquet"))
    write_json(
        path,
        {
            "day": day,
            "rows": joined.height,
            "max_errors": errors,
            "low_norm_cosine_changes": low_norm_changes,
            "norm_comparison_floor": float(np.sqrt(np.finfo(np.float32).eps)),
            "comparison_policy": (
                "native scores and ID availability guarded; stable-norm cosine checked; "
                "all ranking arms use the same fresh factor snapshot"
            ),
        },
    )


def frame(day: int, policy: str, *, sampled: bool = False) -> pl.DataFrame:
    from recsys.benchmarks.training import sample_negatives

    cfg = config()
    root = Path(cfg["output_dir"])
    pool = pl.read_parquet(root / str(day) / f"{policy}_pool.parquet").rename(
        {"score": "retrieval_score"}
    )
    targets = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "targets.parquet")
    result = pool.join(
        targets.with_columns(pl.lit(1).alias("label")), on=KEYS, how="left", validate="1:1"
    ).with_columns(pl.col("label").fill_null(0))
    if sampled:
        result = result.join(targets.select("request_id").unique(), on="request_id", how="semi")
        result = sample_negatives(result, cfg["negative_count"], cfg["seed"], hard=False)
    expected = result.height
    for path in [
        root / str(day) / "behavior.parquet",
        root / str(day) / "multiday_features.parquet",
        root / "factors" / str(day) / "features.parquet",
    ]:
        result = result.join(pl.read_parquet(path), on=KEYS, validate="1:1")
    if (
        result.height != expected
        or result.select(pl.any_horizontal(pl.all().is_null()).any()).item()
    ):
        raise ValueError("Incomplete reranking features")
    return result
