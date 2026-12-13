from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl

from recsys.baseline import paired_interval
from recsys.expanded.config import ExpandedConfig, freeze, write_json
from recsys.expanded.data import ExpandedData
from recsys.expanded.pools import coverage, prepare_pool, retrieval_rows


def choose_family(delta: float, lower: float, threshold: float) -> str:
    return "als" if round(delta, 12) >= threshold and lower > 0 else "light"


def run(config: ExpandedConfig, split: str = "validation") -> None:
    freeze(config, "retrieval", ["resources", "data", "pools", "audit"])
    data = ExpandedData(config)
    days = data.protocol.validation_days if split == "validation" else data.protocol.test_days
    rows = pl.DataFrame(retrieval_rows(data, days))
    rows.write_csv(data.output / f"retrieval_{split}_daily.csv")
    summary = (
        rows.group_by("family", "limit")
        .agg(
            pl.col("positive_queries", "candidate_rows", "scored_queries").sum(),
            *[
                (
                    (pl.col(metric) * pl.col("positive_queries")).sum()
                    / pl.col("positive_queries").sum()
                ).alias(metric)
                for metric in ["candidate_recall", "oracle_ndcg_10"]
            ],
            pl.col("positive_groups_found").sum(),
        )
        .sort("limit", "family")
    )
    summary.write_csv(data.output / f"retrieval_{split}.csv")
    comparisons: list[dict[str, Any]] = []
    for limit in config.retrieval_limits:
        parts: dict[str, list[pl.DataFrame]] = {"light": [], "als": []}
        additions = lost = 0
        for day in days:
            queries, targets, _ = data.selected(day)
            hit_sets = {}
            for family in parts:
                pool = pl.read_parquet(prepare_pool(data, day, family))
                covered = coverage(targets, pool, limit).join(
                    queries.select("request_id", "user_id"), on="request_id"
                )
                covered.write_parquet(data.output / str(day) / f"coverage_{family}_{limit}.parquet")
                parts[family].append(
                    covered.select(
                        "request_id", "user_id", pl.col("candidate_recall").alias("ndcg_10")
                    )
                )
                hit_sets[family] = (
                    pool.filter(pl.col("rank") <= limit)
                    .join(targets, on=["request_id", "item_id"], how="inner")
                    .select("request_id", "item_id")
                )
            additions += (
                hit_sets["als"]
                .join(hit_sets["light"], on=["request_id", "item_id"], how="anti")
                .height
            )
            lost += (
                hit_sets["light"]
                .join(hit_sets["als"], on=["request_id", "item_id"], how="anti")
                .height
            )
        interval = paired_interval(
            pl.concat(parts["light"]), pl.concat(parts["als"]), data.config.seed
        )
        comparisons.append(
            {
                "limit": limit,
                "delta_recall": interval["delta_ndcg_10"],
                "ci_low": interval["ci_low"],
                "ci_high": interval["ci_high"],
                "added_target_pairs": additions,
                "lost_target_pairs": lost,
            }
        )
    pl.DataFrame(comparisons).write_csv(data.output / f"als_incremental_{split}.csv")
    if split == "validation":
        broadest = next(row for row in comparisons if row["limit"] == max(config.retrieval_limits))
        family = choose_family(
            broadest["delta_recall"], broadest["ci_low"], config.als_min_incremental_recall
        )
        write_json(
            data.output / "selected_family.json",
            {
                "family": family,
                "decision_split": split,
                "budget": max(config.retrieval_limits),
                "rule": "ALS increment >= configured threshold and paired user CI lower > 0",
                "threshold": config.als_min_incremental_recall,
                "observed": broadest,
            },
        )
    print(json.dumps(summary.to_dicts()), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/expanded.toml"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    if (
        args.split == "test"
        and not (Path(ExpandedConfig.load(args.config).output_dir) / "selection.json").exists()
    ):
        raise ValueError("Fix model selection on validation before opening control days")
    run(ExpandedConfig.load(args.config), args.split)


if __name__ == "__main__":
    main()
