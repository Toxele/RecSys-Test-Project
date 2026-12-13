from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import polars as pl
import pyarrow.parquet as pq

from recsys.baseline_data import DAY_US
from recsys.metrics import query_metrics, summarize_metrics


@dataclass(frozen=True)
class TemporalConfig:
    name: str
    data_dir: str
    output_dir: str
    anchor_hours: int
    horizon_days: int
    train_days: list[int]
    validation_days: list[int]
    test_days: list[int]
    primary_metric: str
    empty_target_ndcg: float

    @classmethod
    def load(cls, path: Path) -> TemporalConfig:
        with path.open("rb") as stream:
            config = cls(**tomllib.load(stream))
        roles = [config.train_days, config.validation_days, config.test_days]
        if any(not days or days != sorted(set(days)) for days in roles):
            raise ValueError("Cutoffs must be nonempty, ordered, and unique")
        if config.horizon_days != 1 or not 1 <= config.anchor_hours <= 24:
            raise ValueError("Expected a 24-hour target horizon and a valid anchor window")
        if any(max(left) + config.horizon_days > min(right) for left, right in pairwise(roles)):
            raise ValueError("Target windows overlap the next split")
        if max(config.test_days) > -config.horizon_days:
            raise ValueError("Incomplete target horizon")
        if config.primary_metric != "ndcg_10_positive" or config.empty_target_ndcg != 0:
            raise ValueError(
                "This protocol reports positive-query NDCG and all-query NDCG with zeros"
            )
        return config

    def schedule(self) -> list[tuple[int, str]]:
        return [
            (day, role)
            for role, days in (
                ("train", self.train_days),
                ("validation", self.validation_days),
                ("test", self.test_days),
            )
            for day in days
        ]


def anchor_events(
    history: pl.LazyFrame, config: TemporalConfig, *, cutoffs: list[int] | None = None
) -> pl.LazyFrame:
    # Ceil assigns a view to the next common cutoff, including a view exactly at T.
    cutoff_day = (pl.col("event_time_offset_us") + DAY_US - 1) // DAY_US
    return (
        history.filter(pl.col("event_type") == "view")
        .select("user_id", "item_id", "event_time_offset_us")
        .with_columns(cutoff_day.cast(pl.Int16).alias("cutoff_day"))
        .filter(
            pl.col("cutoff_day").is_in(
                cutoffs if cutoffs is not None else [day for day, _ in config.schedule()]
            )
            & (
                pl.col("event_time_offset_us")
                >= pl.col("cutoff_day").cast(pl.Int64) * DAY_US - config.anchor_hours * DAY_US // 24
            )
        )
    )


def make_queries(views: pl.DataFrame, catalog: pl.DataFrame, day: int) -> pl.DataFrame:
    return (
        views.group_by("user_id", "item_id")
        .agg(pl.col("event_time_offset_us").max().alias("anchor_view_offset_us"))
        .join(catalog, on="item_id", how="inner")
        .drop_nulls(["microcat_id", "region_id"])
        .sort(
            ["user_id", "microcat_id", "region_id", "anchor_view_offset_us", "item_id"],
            descending=[False, False, False, True, False],
        )
        .unique(["user_id", "microcat_id", "region_id"], keep="first", maintain_order=True)
        .rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"})
        .with_columns(
            pl.lit(day).cast(pl.Int16).alias("cutoff_day"),
            pl.format(f"{day}:{{}}:{{}}", pl.col("user_id"), pl.col("anchor_item_id")).alias(
                "request_id"
            ),
        )
    )


def first_contacts(history: pl.LazyFrame) -> pl.LazyFrame:
    return (
        history.filter(pl.col("event_type") == "first_text_message")
        .group_by("user_id", "item_id")
        .agg(
            pl.col("event_time_offset_us").min().alias("first_contact_us"),
            pl.len().alias("raw_message_rows"),
        )
    )


def make_targets(queries: pl.DataFrame, contacts: pl.DataFrame, day: int) -> pl.DataFrame:
    cutoff = day * DAY_US
    return (
        contacts.filter(
            (pl.col("first_contact_us") > cutoff) & (pl.col("first_contact_us") <= cutoff + DAY_US)
        )
        .join(
            queries.select("request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"),
            on=["user_id", "microcat_id", "region_id"],
            how="inner",
        )
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("request_id", "item_id")
        .unique()
    )


def filter_contacts(candidates: pl.DataFrame, contacts: pl.DataFrame, day: int) -> pl.DataFrame:
    """Views remain eligible. Only already contacted user-item pairs are removed."""
    return candidates.join(
        contacts.filter(pl.col("first_contact_us") <= day * DAY_US).select("user_id", "item_id"),
        on=["user_id", "item_id"],
        how="anti",
    )


def evaluate(
    queries: pl.DataFrame, targets: pl.DataFrame, ranked: pl.DataFrame
) -> dict[str, float]:
    metrics = query_metrics(queries, targets, ranked)
    values = summarize_metrics(metrics)
    positive = metrics.filter(pl.col("relevant_items") > 0)
    values.update(
        target_query_share=positive.height / metrics.height if metrics.height else 0,
        users=float(metrics["user_id"].n_unique()),
        positive_users=float(positive["user_id"].n_unique()),
        user_macro_ndcg_10_positive=float(
            positive.group_by("user_id").agg(pl.col("ndcg_10").mean())["ndcg_10"].mean() or 0
        ),
    )
    return values


def freeze(config: TemporalConfig) -> None:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    inputs = {
        path.name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in sorted(Path(config.data_dir).glob("*.parquet"))
    }
    contract = {
        "config": asdict(config),
        "input_stats": inputs,
        "source_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "polars": pl.__version__,
        "catalog_assumption": "collection-time catalog used for historical eligibility",
    }
    path = output / "experiment.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != contract:
        raise ValueError("Protocol or inputs changed. Choose a new output_dir.")
    path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    source = output / "source"
    source.mkdir(exist_ok=True)
    for path in (Path(__file__), Path("pyproject.toml"), Path("uv.lock")):
        (source / path.name).write_bytes(path.read_bytes())


def prepare(config: TemporalConfig) -> None:
    freeze(config)
    output, data = Path(config.output_dir), Path(config.data_dir)
    history = pl.scan_parquet(data / "history.parquet")
    catalog = pl.read_parquet(data / "catalog.parquet")
    inventory = [
        {
            "file": path.name,
            "rows": pq.ParquetFile(path).metadata.num_rows,
            "bytes": path.stat().st_size,
            "columns": len(pq.ParquetFile(path).schema_arrow.names),
        }
        for path in sorted(data.glob("*.parquet"))
    ]
    pl.DataFrame(inventory).write_csv(output / "files.csv")
    contact_path = output / "first_contacts.parquet"
    if not contact_path.exists():
        print("Preparing first-contact index for all users", flush=True)
        first_contacts(history).sink_parquet(contact_path)
    raw_contacts = pl.read_parquet(contact_path)
    contacts = raw_contacts.join(catalog, on="item_id", how="inner")
    (output / "contacts.json").write_text(
        json.dumps(
            {
                "raw_message_rows": raw_contacts["raw_message_rows"].sum(),
                "unique_user_item_contacts": raw_contacts.height,
                "unique_contacting_users": raw_contacts["user_id"].n_unique(),
                "pairs_with_multiple_message_rows": raw_contacts.filter(
                    pl.col("raw_message_rows") > 1
                ).height,
                "max_message_rows_per_pair": raw_contacts["raw_message_rows"].max(),
                "contacts_in_collection_catalog": contacts.height,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Message rows={raw_contacts['raw_message_rows'].sum()}, "
        f"distinct user-item contacts={raw_contacts.height}",
        flush=True,
    )
    del raw_contacts
    views_dir = output / "anchor_events"
    marker = output / "anchor_events_complete.json"
    if not marker.exists():
        print("Partitioning six-hour anchor events, all users", flush=True)
        anchor_events(history, config).sink_parquet(
            pl.PartitionBy(views_dir, key="cutoff_day", include_key=True)
        )
        marker.write_text("{}", encoding="utf-8")
    audit_path = output / "request_reproduction.json"
    if not audit_path.exists():
        print("Checking anchor reconstruction against requests_extra", flush=True)
        observed = make_queries(anchor_events(history, config, cutoffs=[0]).collect(), catalog, 0)
        expected = pl.read_parquet(data / "requests_extra.parquet")
        keys = ["user_id", "anchor_item_id"]
        matched = observed.join(expected, on=keys, suffix="_expected")
        expected_markets = expected.join(
            catalog.rename({"item_id": "anchor_item_id"}), on="anchor_item_id"
        )
        aligned = observed.join(
            expected_markets, on=["user_id", "microcat_id", "region_id"], suffix="_expected"
        )
        audit_path.write_text(
            json.dumps(
                {
                    "reconstructed": observed.height,
                    "reconstructed_users": observed["user_id"].n_unique(),
                    "provided": expected.height,
                    "provided_users": expected["user_id"].n_unique(),
                    "matched_pairs": matched.height,
                    "reconstructed_only": observed.join(expected, on=keys, how="anti").height,
                    "provided_only": expected.join(observed, on=keys, how="anti").height,
                    "extra_pairs_for_provided_users": observed.join(
                        expected.select("user_id").unique(), on="user_id", how="semi"
                    )
                    .join(expected, on=keys, how="anti")
                    .height,
                    "timestamp_mismatches": matched.filter(
                        pl.col("anchor_view_offset_us") != pl.col("anchor_view_offset_us_expected")
                    ).height,
                    "matched_market_queries": aligned.height,
                    "market_timestamp_mismatches": aligned.filter(
                        pl.col("anchor_view_offset_us") != pl.col("anchor_view_offset_us_expected")
                    ).height,
                    "tied_anchor_id_differences": aligned.filter(
                        (
                            pl.col("anchor_view_offset_us")
                            == pl.col("anchor_view_offset_us_expected")
                        )
                        & (pl.col("anchor_item_id") != pl.col("anchor_item_id_expected"))
                    ).height,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    rows = []
    for day, role in config.schedule():
        started = perf_counter()
        directory = output / str(day)
        directory.mkdir(exist_ok=True)
        complete = directory / "complete.json"
        if complete.exists():
            rows.append(json.loads(complete.read_text()))
            continue
        views = pl.read_parquet(views_dir / f"cutoff_day={day}" / "*.parquet")
        queries = make_queries(views, catalog, day)
        del views
        targets = make_targets(queries, contacts, day)
        counts = targets.group_by("request_id").len(name="relevant_items")
        query_labels = queries.select("request_id", "user_id").join(
            counts, on="request_id", how="inner"
        )
        summary = {
            "day": day,
            "split": role,
            "queries": queries.height,
            "users": queries["user_id"].n_unique(),
            "positive_queries": counts.height,
            "positive_users": query_labels["user_id"].n_unique(),
            "request_target_pairs": targets.height,
            "positive_share": counts.height / queries.height,
            "seconds": perf_counter() - started,
        }
        queries.write_parquet(directory / "queries.parquet")
        targets.write_parquet(directory / "targets.parquet")
        complete.write_text(json.dumps(summary), encoding="utf-8")
        rows.append(summary)
        print(json.dumps(summary), flush=True)
    daily = pl.DataFrame(rows)
    daily.write_csv(output / "daily_summary.csv")
    totals = (
        daily.group_by("split")
        .agg(pl.col("queries", "positive_queries", "request_target_pairs").sum())
        .with_columns(
            (pl.col("queries") / pl.col("queries").sum()).alias("query_fraction"),
            (pl.col("positive_queries") / pl.col("positive_queries").sum()).alias(
                "positive_fraction"
            ),
        )
    )
    totals.write_csv(output / "split_summary.csv")
    print(totals, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare full temporal query and label sets")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/temporal.toml"))
    args = parser.parse_args()
    prepare(TemporalConfig.load(args.config))


if __name__ == "__main__":
    main()
