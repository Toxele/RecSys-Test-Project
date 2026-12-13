from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from pathlib import Path

import polars as pl

from recsys.baseline_data import DAY_US, FEATURE_SETS
from recsys.benchmarks.data import features
from recsys.expanded.config import ExpandedConfig, write_json
from recsys.expanded.data import ExpandedData
from recsys.expanded.pools import prepare_pool
from recsys.expanded.resources import measure

KEYS = ["request_id", "item_id"]
MARKET = ["user_id", "microcat_id", "region_id"]
SOURCES = ["fixed", "popularity", "personalized", "covisitation", "implicit_als", "memory"]
SOURCE_FEATURES = [f"source_{s}_{v}" for s in SOURCES for v in ["rank", "native"]]
CHEAP_COLUMNS = ["retrieval_score", *SOURCE_FEATURES, "memory_strength"]
COLUMNS = [*FEATURE_SETS["no_week"], *CHEAP_COLUMNS]


def load_config() -> dict:
    return tomllib.loads(Path("configs/experiments/integration.toml").read_text(encoding="utf-8"))


def freeze(cfg: dict) -> None:
    root = Path(cfg["output_dir"])
    files = [
        Path("configs/experiments/integration.toml"),
        Path("uv.lock"),
        Path("pyproject.toml"),
        *Path("src/recsys/integration").glob("*.py"),
        *Path("src/recsys/benchmarks").glob("*.py"),
        *Path("src/recsys/expanded").glob("*.py"),
        *Path("src/recsys/baselines").rglob("*.py"),
        Path("src/recsys/metrics.py"),
        Path("src/recsys/baseline.py"),
        Path("src/recsys/baseline_data.py"),
        Path("src/recsys/reranking/data.py"),
    ]
    signature = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    contract = {"config": cfg, "files": signature}
    path = root / "contract.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != contract:
        raise ValueError("Integration contract changed; use a new output directory")
    write_json(path, contract)
    for source in files:
        destination = root / "source" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def memory_source(
    events: pl.DataFrame, queries: pl.DataFrame, catalogue: pl.DataFrame, day: int, cfg: dict
) -> pl.DataFrame:
    if events.height and events["event_time_offset_us"].max() > day * DAY_US:
        raise ValueError("Future event in memory")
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
            ).alias("memory_strength")
        )
        .group_by("user_id", "item_id")
        .agg(pl.col("memory_strength").sum())
    )
    contacts = (
        events.filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id")
        .unique()
    )
    result = (
        memory.join(catalogue, on="item_id")
        .join(queries.select("request_id", *MARKET, "anchor_item_id"), on=MARKET)
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .join(contacts, on=["user_id", "item_id"], how="anti")
        .sort(["request_id", "memory_strength", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("memory_rank"))
        .filter(pl.col("memory_rank") <= cfg["memory_items"])
    )
    return result.select(
        "request_id", pl.col("item_id").cast(pl.Int64), "memory_rank", "memory_strength"
    )


def combine(
    pool: pl.DataFrame, memory: pl.DataFrame, *, enabled: bool, limit: int, offset: int
) -> pl.DataFrame:
    if pool.select(KEYS).is_duplicated().any() or memory.select(KEYS).is_duplicated().any():
        raise ValueError("Duplicate input candidate")
    if enabled:
        extra = memory.select(*KEYS, (1 / (offset + pl.col("memory_rank"))).alias("score"))
        scores = (
            pl.concat([pool.select(*KEYS, "score"), extra])
            .group_by(KEYS)
            .agg(pl.col("score").sum())
        )
        result = scores.join(pool.drop("score", "rank"), on=KEYS, how="left")
        result = result.join(memory, on=KEYS, how="left").with_columns(
            pl.col("memory_rank").fill_null(51).alias("source_memory_rank"),
            pl.col("memory_rank").is_not_null().cast(pl.Int8).alias("source_memory_native"),
            pl.col("memory_strength").fill_null(0),
        )
    else:
        result = pool.drop("rank").with_columns(
            pl.lit(51).alias("source_memory_rank"),
            pl.lit(0).alias("source_memory_native"),
            pl.lit(0.0).alias("memory_strength"),
        )
    for source in SOURCES[:-1]:
        for kind, missing in [("rank", 101), ("native", 0)]:
            name = f"source_{source}_{kind}"
            result = result.with_columns(
                pl.col(name).fill_null(missing)
                if name in result.columns
                else pl.lit(missing).alias(name)
            )
    return (
        result.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").alias("rank"))
        .filter(pl.col("rank") <= limit)
        .select(*KEYS, "score", "rank", *SOURCE_FEATURES, "memory_strength")
    )


class Data:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.root = Path(cfg["output_dir"])
        self.raw = ExpandedData(ExpandedConfig.load(Path(cfg["expanded_config"])))
        old = json.loads(
            (self.raw.legacy / "experiment_retrieval.json").read_text(encoding="utf-8")
        )
        actual = tomllib.loads(Path(self.raw.config.protocol_config).read_text(encoding="utf-8"))
        if actual != old["protocol"]["config"]:
            raise ValueError("Temporal protocol differs from cached labels")
        for name, stats in old["protocol"]["input_stats"].items():
            file = self.raw.raw / name
            if (
                file.stat().st_size != stats["bytes"]
                or file.stat().st_mtime_ns != stats["mtime_ns"]
            ):
                raise ValueError("Dataset changed")

    def pool(self, day: int, family: str, memory: bool, limit: int = 500) -> pl.DataFrame:
        tag = f"{family}_{int(memory)}"
        path = self.root / str(day) / f"pool_{tag}.parquet"
        if path.with_suffix(".complete.json").exists():
            return pl.read_parquet(path).filter(pl.col("rank") <= limit)
        self.prepare(day, family)
        return pl.read_parquet(path).filter(pl.col("rank") <= limit)

    def prepare(self, day: int, family: str) -> None:
        directory = self.root / str(day)
        marker = directory / f"{family}.complete.json"
        if marker.exists():
            return
        directory.mkdir(parents=True, exist_ok=True)
        q, t, _ = self.raw.selected(day)
        memory_path = directory / "memory.parquet"
        if memory_path.exists():
            memory = pl.read_parquet(memory_path)
        else:
            with measure(self.root, "memory_retrieval", day=day):
                memory = memory_source(
                    self.raw.history(day, q.select("user_id")), q, self.raw.catalog, day, self.cfg
                )
                memory.write_parquet(memory_path)
        pool = pl.read_parquet(prepare_pool(self.raw, day, family))
        for source in ["fixed", "popularity"]:
            if f"source_{source}_native" in pool.columns:
                pool = pool.drop(f"source_{source}_native")
            if f"source_{source}_rank" in pool.columns:
                pool = pool.drop(f"source_{source}_rank")
            source_frame = pl.read_parquet(self.raw.source_path(day, source))
            pool = pool.join(
                source_frame.select(
                    *KEYS,
                    pl.col("rank").alias(f"source_{source}_rank"),
                    (pl.col("source") == "model").cast(pl.Int8).alias(f"source_{source}_native"),
                ),
                on=KEYS,
                how="left",
            )
        for enabled in [False, True]:
            with measure(self.root, "merge_candidates", day=day, family=family, memory=enabled):
                frame = combine(
                    pool, memory, enabled=enabled, limit=500, offset=self.cfg["rrf_offset"]
                )
                if frame.select(KEYS).is_duplicated().any():
                    raise ValueError("Duplicate candidate")
                if frame["request_id"].n_unique() != q.height:
                    raise ValueError("Lost query in retrieval")
                file = directory / f"pool_{family}_{int(enabled)}.parquet"
                frame.write_parquet(file)
                write_json(file.with_suffix(".complete.json"), {"rows": frame.height})
        # All underlying behavioral features use the same frozen producers.
        with measure(self.root, "reuse_feature_lookup", day=day, family=family):
            columns = [*KEYS, "label", *FEATURE_SETS["no_week"]]
            cache = self.raw.feature_path(day, family)
            if not cache.with_suffix(".complete.json").exists():
                from recsys.expanded.pools import prepare_features

                prepare_features(self.raw, day, family)
            frames = [pl.read_parquet(cache).select(columns)]
            memory_cache = Path(self.cfg["memory_ranker_dir"]) / str(day) / "with_memory.parquet"
            frames.append(pl.read_parquet(memory_cache).select(columns))
            lookup = pl.concat(frames, how="vertical_relaxed").unique(KEYS, keep="first")
            requested = pl.read_parquet(directory / f"pool_{family}_1.parquet")
            missing = requested.join(lookup.select(KEYS), on=KEYS, how="anti")
            if missing.height:
                extra = features(
                    missing,
                    q,
                    t,
                    self.raw.item_stats(day),
                    self.raw.history(day, q.select("user_id")),
                    self.raw.catalog,
                    day,
                ).select(columns)
                lookup = pl.concat([lookup, extra], how="vertical_relaxed")
            lookup.write_parquet(directory / f"lookup_{family}.parquet")
        write_json(marker, {"day": day, "family": family})

    def frame(self, day: int, spec: dict, *, cheap: bool = False) -> pl.DataFrame:
        if spec.get("cascade"):
            pool = pl.read_parquet(
                self.root / str(day) / f"selected_{spec['family']}_{int(spec['memory'])}.parquet"
            )
        else:
            pool = self.pool(day, spec["family"], spec["memory"], spec["limit"])
        frame = pool.select(
            *KEYS, pl.col("score").alias("retrieval_score"), *SOURCE_FEATURES, "memory_strength"
        )
        if cheap:
            targets = pl.read_parquet(self.raw.legacy / str(day) / "targets.parquet")
            return frame.join(
                targets.with_columns(pl.lit(1).alias("label")), on=KEYS, how="left"
            ).with_columns(pl.col("label").fill_null(0))
        lookup = pl.read_parquet(self.root / str(day) / f"lookup_{spec['family']}.parquet")
        result = frame.join(lookup, on=KEYS)
        if (
            result.height != frame.height
            or result.select(pl.any_horizontal(pl.all().is_null()).any()).item()
        ):
            raise ValueError("Missing behavioral feature")
        return result
