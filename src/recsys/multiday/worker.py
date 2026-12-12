from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from recsys.als_features.factors import matrix_path
from recsys.baseline_data import DAY_US
from recsys.baselines.common import top_indices
from recsys.baselines.covisitation.model import score_seeds
from recsys.baselines.personalized.model import make_profiles
from recsys.expanded.config import write_json
from recsys.expanded.resources import measure
from recsys.multiday.graph import fit, windows
from recsys.representations.run import source_path

SCHEMA = {
    "request_id": pl.String,
    "item_id": pl.Int64,
    "rank": pl.Int64,
    "score": pl.Float64,
    "source": pl.String,
}
VARIANTS = ["window3", "window7", "window7_decay"]


def config() -> dict:
    return tomllib.loads(Path("configs/experiments/multiday.toml").read_text(encoding="utf-8"))


class Writer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.writer: pq.ParquetWriter | None = None
        self.rows = 0

    def write(self, records: list[dict]) -> None:
        if not records:
            return
        frame = pl.DataFrame(records, schema=SCHEMA)
        arrow = frame.to_arrow()
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, arrow.schema, compression="zstd")
        self.writer.write_table(arrow)
        self.rows += frame.height

    def close(self) -> None:
        if self.writer:
            self.writer.close()
        else:
            pl.DataFrame(schema=SCHEMA).write_parquet(self.path)


def predictions(
    q: pl.DataFrame, graph: dict, profiles: dict, contacts: dict, limit: int
) -> list[dict]:
    output = []
    for row in q.iter_rows(named=True):
        ids, scores = score_seeds(profiles[row["request_id"]], graph)
        selected = top_indices(
            ids, scores, limit, contacts.get(row["user_id"], set()) | {int(row["anchor_item_id"])}
        )
        output.extend(
            {
                "request_id": row["request_id"],
                "item_id": int(ids[index]),
                "score": float(scores[index]),
                "rank": rank,
                "source": "model",
            }
            for rank, index in enumerate(selected, 1)
        )
    return output


def run(
    day: int,
    pilot_markets: int | None = None,
    *,
    variant: str | None = None,
    output_dir: Path | None = None,
    allow_training: bool = False,
) -> None:
    cfg = config()
    allowed_days = cfg["rolling_days"] + cfg["validation_days"]
    if allow_training:
        allowed_days += list(range(-21, -4))
    if day not in allowed_days:
        raise ValueError("Cutoff outside registered retrieval schedule")
    variants = [variant] if variant else VARIANTS
    if not set(variants).issubset(VARIANTS):
        raise ValueError("Unknown registered variant")
    root = output_dir if output_dir is not None else Path(cfg["output_dir"])
    directory = root / (f"pilot-{day}" if pilot_markets else str(day))
    marker = directory / "sources.complete.json"
    if marker.exists():
        info = json.loads(marker.read_text(encoding="utf-8"))
        if not set(variants).issubset(info["source_rows"]):
            raise ValueError("Cached source set differs from requested variants")
        return
    directory.mkdir(exist_ok=True, parents=True)
    q = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
    matrix_path_, markets, classic, _ = matrix_path(day, q)
    q = q.join(markets, on=["microcat_id", "region_id"], validate="m:1")
    if pilot_markets:
        chosen = q["market_id"].unique().sort().head(pilot_markets)
        q = q.filter(pl.col("market_id").is_in(chosen.implode()))
        markets = markets.filter(pl.col("market_id").is_in(chosen.implode()))
    events = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "user_history.parquet")
    if events["event_time_offset_us"].max() > day * DAY_US:
        raise ValueError("Future profile event")
    profiles = make_profiles(events, q, markets, day, classic)
    del events
    contacts = (
        pl.scan_parquet("artifacts/temporal-full-v2/first_contacts.parquet")
        .filter(pl.col("first_contact_us") <= day * DAY_US)
        .join(q.select("user_id").unique().lazy(), on="user_id", how="semi")
        .select("user_id", "item_id")
        .collect()
    )
    contact_map = {
        r["user_id"]: set(r["items"])
        for r in contacts.group_by("user_id")
        .agg(pl.col("item_id").alias("items"))
        .iter_rows(named=True)
    }
    del contacts
    current = (
        pl.scan_parquet("dataset/public_dataset/catalog.parquet")
        .select("item_id", "microcat_id", "region_id")
        .join(markets.lazy(), on=["microcat_id", "region_id"])
        .select("item_id", "market_id")
        .collect()
    )
    catalogs = current.partition_by("market_id", as_dict=True)
    del current
    matrix = (
        pl.scan_parquet(matrix_path_)
        .join(markets.select("market_id").lazy(), on="market_id", how="semi")
        .collect()
    )
    if (
        matrix["last_us"].max() > day * DAY_US
        or matrix["last_us"].min() <= (day - classic.fit_days) * DAY_US
    ):
        raise ValueError("Wrong graph window or cutoff")
    input_rows = matrix.height
    max_input = int(matrix["last_us"].max())
    parts = matrix.partition_by("market_id", as_dict=True)
    empty = matrix.clear()
    del matrix
    frozen = pl.read_parquet(source_path(day, "personalized")).filter(pl.col("source") == "model")
    qgroups = q.sort("market_id", "request_id").partition_by("market_id", as_dict=True)
    costs = dict.fromkeys(variants, 0.0)
    writers = {name: Writer(directory / f"{name}.tmp.parquet") for name in variants}
    checked = 0
    with measure(root, "multiday_sources", day=day, pilot_markets=pilot_markets) as cost:
        started = perf_counter()
        for number, (key, group) in enumerate(qgroups.items(), 1):
            data = parts.pop(key, empty)
            if not data.height:
                continue
            allowed = catalogs.pop(key)["item_id"].to_numpy()
            seed_ids = np.array(
                sorted({item for r in group["request_id"] for item, _ in profiles[r]}),
                dtype=np.int64,
            )
            # Exact source reproduction on a bounded number of real markets.
            if number <= (pilot_markets or 3):
                daily = predictions(
                    group,
                    fit(windows(data, 1), allowed, seed_ids, classic, day),
                    profiles,
                    contact_map,
                    cfg["source_limit"],
                )
                actual = pl.DataFrame(daily, schema=SCHEMA).sort("request_id", "rank")
                expected = frozen.join(
                    group.select("request_id"), on="request_id", how="semi"
                ).sort("request_id", "rank")
                if not actual.select("request_id", "item_id", "rank").equals(
                    expected.select("request_id", "item_id", "rank")
                ):
                    raise ValueError(f"Daily source reproduction failed in market={key}")
                if not np.allclose(
                    actual["score"].to_numpy(), expected["score"].to_numpy(), rtol=1e-6, atol=1e-7
                ):
                    raise ValueError("Daily score reproduction failed")
                checked += actual.height
            baskets7 = None
            for name in variants:
                before = perf_counter()
                if name == "window3":
                    baskets = windows(data, 3)
                else:
                    if baskets7 is None:
                        baskets7 = windows(data, 7)
                    baskets = baskets7
                graph = fit(
                    baskets,
                    allowed,
                    seed_ids,
                    classic,
                    day,
                    cfg["event_half_life_days"] if name.endswith("decay") else None,
                )
                writers[name].write(
                    predictions(group, graph, profiles, contact_map, cfg["source_limit"])
                )
                costs[name] += perf_counter() - before
                del graph, baskets
            del baskets7, data
            if number <= 3 or number % 100 == 0:
                print(
                    f"Day={day}: markets {number}/{len(qgroups)}, {perf_counter() - started:.1f}s",
                    flush=True,
                )
        for name, writer in writers.items():
            writer.close()
            writer.path.replace(directory / f"{name}.parquet")
    write_json(
        marker,
        {
            "day": day,
            "pilot_markets": pilot_markets,
            "markets": len(qgroups),
            "queries": q.height,
            "input_rows": input_rows,
            "max_input_us": max_input,
            "daily_native_pairs_verified": checked,
            "variant_seconds": costs,
            "cost": cost,
            "source_rows": {name: w.rows for name, w in writers.items()},
        },
    )
    print(json.dumps({"day": day, "cost": cost, "variant_seconds": costs}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", type=int, required=True)
    parser.add_argument("--pilot-markets", type=int)
    args = parser.parse_args()
    run(args.day, args.pilot_markets)
