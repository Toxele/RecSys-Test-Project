from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from recsys.baseline_data import DAY_US, BaselineConfig, dataset_manifest
from recsys.benchmarks.data import features, fixed_candidates, pair_stats
from recsys.expanded.config import write_json


def select_queries(full: pl.DataFrame, protocol: BaselineConfig, day: int) -> pl.DataFrame:
    return (
        full.filter(
            (pl.col("user_id").hash(seed=protocol.seed) % protocol.sample_modulo == 0)
            & (
                pl.col("anchor_view_offset_us")
                > day * DAY_US - protocol.anchor_hours * DAY_US // 24
            )
        )
        .with_columns(
            pl.struct("user_id", "anchor_item_id").hash(seed=protocol.seed).alias("order")
        )
        .sort("order")
        .head(protocol.max_queries)
        .drop("order")
    )


def prepare(protocol: BaselineConfig) -> list[tuple[int, str, Path]]:
    root = Path(protocol.output_dir)
    schedule = [
        (day, role, root / "prepared" / str(day))
        for role, days in [
            ("train", protocol.train_days),
            ("validation", protocol.validation_days),
            ("test", protocol.test_days),
        ]
        for day in days
    ]
    if all((path / "complete.json").exists() for _, _, path in schedule):
        return schedule
    # Exact original user cohort and deduplicated event history, with its input signature checked.
    original = Path("artifacts/baseline-v1")
    manifest = dataset_manifest(protocol)
    source = original / f"user_sample_{protocol.sample_modulo}_{protocol.seed}.parquet"
    if json.loads(source.with_suffix(".json").read_text()) != manifest:
        raise ValueError("Historical user sample does not match the current dataset")
    destination = root / source.name
    if not destination.exists():
        destination.write_bytes(source.read_bytes())
    events = pl.read_parquet(destination)
    if events.filter(
        pl.col("user_id").hash(seed=protocol.seed) % protocol.sample_modulo != 0
    ).height:
        raise ValueError("Wrong original user cohort")
    catalog = pl.read_parquet(Path(protocol.data_dir) / "catalog.parquet")
    for day, role, path in schedule:
        if (path / "complete.json").exists():
            continue
        path.mkdir(exist_ok=True, parents=True)
        full_root = Path("artifacts/temporal-full-v2") / str(day)
        q = select_queries(pl.read_parquet(full_root / "queries.parquet"), protocol, day)
        if q.select("user_id", "microcat_id", "region_id").is_duplicated().any():
            raise ValueError("Repeated user-market query")
        t = pl.read_parquet(full_root / "targets.parquet").join(
            q.select("request_id"), on="request_id", how="semi"
        )
        past = events.filter(pl.col("event_time_offset_us") <= day * DAY_US)
        stats = pl.read_parquet(Path("artifacts/research-v1/item_stats") / f"{day}.parquet")
        contacts = (
            past.filter(pl.col("event_type") == "first_text_message")
            .select("user_id", "item_id")
            .unique()
        )
        ranked = fixed_candidates(q, catalog, stats, pair_stats(past), contacts)
        f = features(ranked, q, t, stats, past, catalog, day)
        if f.select(pl.any_horizontal(pl.all().is_null()).any()).item():
            raise ValueError("Missing corrected input feature")
        q.write_parquet(path / "queries_full.parquet")
        q.select("request_id", "user_id", "anchor_item_id").write_parquet(path / "queries.parquet")
        t.write_parquet(path / "targets.parquet")
        f.write_parquet(path / "features.parquet")
        write_json(
            path / "complete.json",
            {
                "day": day,
                "role": role,
                "queries": q.height,
                "target_queries": t["request_id"].n_unique(),
                "targets": t.height,
                "rows": f.height,
            },
        )
        print(
            f"Corrected historical snapshot day={day}: queries={q.height}, targets={t.height}",
            flush=True,
        )
    return schedule
