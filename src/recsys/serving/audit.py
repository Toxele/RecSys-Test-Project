from __future__ import annotations

import csv
from pathlib import Path

import polars as pl


def audit(
    queries: pl.DataFrame, top: pl.DataFrame, catalog: pl.DataFrame, contacts: pl.DataFrame
) -> dict:
    if queries["request_id"].n_unique() != queries.height:
        raise ValueError("Duplicate input request IDs")
    if top.select("request_id", "item_id").is_duplicated().any():
        raise ValueError("Duplicate recommendations")
    if top.join(queries.select("request_id"), on="request_id", how="anti").height:
        raise ValueError("Unexpected output request")
    if top.filter((pl.col("rank") < 1) | (pl.col("rank") > 10)).height:
        raise ValueError("Invalid output rank")
    if top.select("request_id", "rank").is_duplicated().any():
        raise ValueError("Duplicate ranks")
    context = top.join(
        queries.select("request_id", "user_id", "anchor_item_id", "microcat_id", "region_id"),
        on="request_id",
        validate="m:1",
    ).join(
        catalog.select(
            "item_id",
            pl.col("microcat_id").alias("item_microcat"),
            pl.col("region_id").alias("item_region"),
        ),
        on="item_id",
        how="left",
        validate="m:1",
    )
    invalid = context.filter(
        pl.col("item_microcat").is_null()
        | pl.col("item_region").is_null()
        | (pl.col("item_microcat") != pl.col("microcat_id"))
        | (pl.col("item_region") != pl.col("region_id"))
        | (pl.col("item_id") == pl.col("anchor_item_id"))
    )
    if invalid.height:
        raise ValueError("Invalid catalog, market or anchor recommendation")
    contacts = contacts.select("user_id", "item_id").unique()
    if context.join(contacts, on=["user_id", "item_id"], how="semi").height:
        raise ValueError("Previously contacted recommendation")
    markets = catalog.group_by("microcat_id", "region_id").len(name="market_items")
    contacted = (
        contacts.join(catalog.select("item_id", "microcat_id", "region_id"), on="item_id")
        .group_by("user_id", "microcat_id", "region_id")
        .len(name="contacted")
    )
    anchor_contacts = contacts.rename({"item_id": "anchor_item_id"}).with_columns(
        pl.lit(1).alias("anchor_contacted")
    )
    counts = top.group_by("request_id").agg(
        pl.len().alias("returned"),
        pl.col("rank").min().alias("first_rank"),
        pl.col("rank").max().alias("last_rank"),
    )
    checks = (
        queries.join(markets, on=["microcat_id", "region_id"], how="left", validate="m:1")
        .join(contacted, on=["user_id", "microcat_id", "region_id"], how="left", validate="m:1")
        .join(anchor_contacts, on=["user_id", "anchor_item_id"], how="left", validate="m:1")
        .join(counts, on="request_id", how="left", validate="1:1")
        .with_columns(pl.col("returned", "contacted", "anchor_contacted").fill_null(0))
        .with_columns(
            (
                pl.col("market_items").cast(pl.Int64)
                - pl.col("contacted")
                - 1
                + pl.col("anchor_contacted")
            ).alias("eligible")
        )
        .with_columns(pl.col("eligible").clip(upper_bound=10).alias("expected"))
    )
    if checks["eligible"].null_count() or checks.filter(pl.col("eligible") < 0).height:
        raise ValueError("Invalid eligible market size")
    if checks.filter(pl.col("returned") != pl.col("expected")).height:
        raise ValueError("Candidate shortage despite sufficient eligible catalog items")
    if checks.filter(
        (pl.col("returned") > 0)
        & ((pl.col("first_rank") != 1) | (pl.col("last_rank") != pl.col("returned")))
    ).height:
        raise ValueError("Non-contiguous ranks")
    short = checks.filter(pl.col("returned") < 10)
    return {
        "queries": queries.height,
        "recommendations": top.height,
        "violations": 0,
        "short_lists": short.select("request_id", "eligible", "returned").to_dicts(),
        "short_list_policy": "min(10, number of eligible catalog items)",
    }


def write_answer(queries: pl.DataFrame, top: pl.DataFrame, path: Path) -> None:
    lists = (
        top.sort("request_id", "rank")
        .group_by("request_id", maintain_order=True)
        .agg(pl.col("item_id").cast(pl.String).str.join(" ").alias("item_ids"))
    )
    answer = (
        queries.select("request_id")
        .join(lists, on="request_id", how="left", maintain_order="left")
        .with_columns(pl.col("item_ids").fill_null(""))
    )
    temporary = path.with_suffix(".tmp.csv")
    answer.write_csv(temporary)
    with temporary.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["request_id", "item_ids"]:
            raise ValueError("Invalid answer header")
        rows = list(reader)
    if [row["request_id"] for row in rows] != queries["request_id"].to_list():
        raise ValueError("Answer request order or membership changed")
    expected = {key: values.split() for key, values in answer.iter_rows()}
    if any((row["item_ids"] or "").split() != expected[row["request_id"]] for row in rows):
        raise ValueError("CSV serialization changed recommendations")
    temporary.replace(path)
