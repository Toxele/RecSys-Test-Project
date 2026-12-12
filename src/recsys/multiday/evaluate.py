from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from recsys.als_features.factors import KEYS, matrix_path
from recsys.als_features.separation import interval
from recsys.expanded.config import write_json
from recsys.multiday.worker import VARIANTS, config
from recsys.representations.run import source_path


def rank(frame: pl.DataFrame, limit: int = 300) -> pl.DataFrame:
    return (
        frame.sort(["request_id", "score", "item_id"], descending=[False, True, False])
        .with_columns(pl.col("item_id").cum_count().over("request_id").cast(pl.Int64).alias("rank"))
        .filter(pl.col("rank") <= limit)
    )


def add_source(base: pl.DataFrame, source: pl.DataFrame, offset: int, limit: int) -> pl.DataFrame:
    if source.select(KEYS).is_duplicated().any():
        raise ValueError("Duplicated source candidate")
    votes = source.select(*KEYS, (1 / (offset + pl.col("rank"))).alias("score"))
    return rank(
        pl.concat([base.select(*KEYS, "score"), votes], how="vertical_relaxed")
        .group_by(KEYS)
        .agg(pl.col("score").sum()),
        limit,
    )


def base_pool(day: int) -> pl.DataFrame:
    frames = []
    for name in ["fixed", "popularity", "covisitation", "personalized", "implicit_als"]:
        frame = pl.read_parquet(source_path(day, name))
        if name not in ["fixed", "popularity"]:
            frame = frame.filter(pl.col("source") == "model")
        frames.append(frame.select(*KEYS, (1 / (60 + pl.col("rank"))).alias("score")))
    memory = pl.read_parquet(Path("artifacts/integration-v1") / str(day) / "memory.parquet")
    frames.append(memory.select(*KEYS, (1 / (60 + pl.col("memory_rank"))).alias("score")))
    full = pl.concat(frames, how="vertical_relaxed").group_by(KEYS).agg(pl.col("score").sum())
    frozen = pl.read_parquet(
        Path("artifacts/integration-v1") / str(day) / "pool_als_1.parquet",
        columns=[*KEYS, "rank", "score"],
    )
    # Keep frozen floating-point sums and tie order for every existing candidate.
    full = (
        full.join(
            frozen.select(*KEYS, pl.col("score").alias("frozen_score")),
            on=KEYS,
            how="left",
            validate="1:1",
        )
        .with_columns(pl.coalesce("frozen_score", "score").alias("score"))
        .drop("frozen_score")
    )
    expected = (
        frozen.filter(pl.col("rank") <= 300)
        .select(*KEYS, pl.col("rank").cast(pl.Int64))
        .sort("request_id", "rank")
    )
    actual = rank(full).select(*KEYS, "rank").sort("request_id", "rank")
    if not actual.equals(expected):
        raise ValueError("Reconstructed baseline differs from frozen Top-300")
    return full


def evaluate_day(day: int) -> None:
    cfg = config()
    root = Path(cfg["output_dir"]) / str(day)
    if (root / "evaluation.complete.json").exists():
        return
    q = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
    targets = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "targets.parquet")
    matrix, markets, _, _ = matrix_path(day, q)
    targets = targets.join(
        q.select("request_id", "user_id", "microcat_id", "region_id"),
        on="request_id",
        validate="m:1",
    ).join(markets, on=["microcat_id", "region_id"], validate="m:1")
    audience = (
        pl.scan_parquet(matrix)
        .join(targets.select("item_id").unique().lazy(), on="item_id", how="semi")
        .group_by("market_id", "item_id")
        .agg(pl.col("user_id").n_unique().alias("audience"))
        .collect()
    )
    targets = targets.join(
        audience, on=["market_id", "item_id"], how="left", validate="m:1"
    ).with_columns(pl.col("audience").fill_null(0))
    base = base_pool(day)
    base300 = rank(base)
    targets = (
        targets.join(
            base.select(KEYS).with_columns(pl.lit(True).alias("base_any")),
            on=KEYS,
            how="left",
            validate="1:1",
        )
        .join(
            base300.select(KEYS).with_columns(pl.lit(True).alias("base_hit")),
            on=KEYS,
            how="left",
            validate="1:1",
        )
        .with_columns(pl.col("base_any", "base_hit").fill_null(False))
    )
    daily = pl.read_parquet(source_path(day, "personalized")).filter(pl.col("source") == "model")
    variants = {
        "baseline": None,
        "daily_vote": daily,
        **{name: pl.read_parquet(root / f"{name}.parquet") for name in VARIANTS},
    }
    outputs = []
    target_outputs = []
    discount = np.array([sum(1 / math.log2(i + 1) for i in range(1, n + 1)) for n in range(11)])
    scopes = {
        "all": pl.lit(True),
        "sparse": pl.col("audience").is_between(1, 5),
        "supported": pl.col("audience") > 0,
        "no_matrix_signal": pl.col("audience") == 0,
    }
    for name, source in variants.items():
        pool = (
            base300
            if source is None
            else add_source(base, source, cfg["rrf_offset"], cfg["candidate_limit"])
        )
        pool.write_parquet(root / f"{name}_pool300.parquet")
        rows = targets.join(
            pool.select(KEYS).with_columns(pl.lit(True).alias("hit")),
            on=KEYS,
            how="left",
            validate="1:1",
        ).with_columns(pl.col("hit").fill_null(False))
        if source is not None:
            rows = rows.join(
                source.select(KEYS).with_columns(pl.lit(True).alias("source_hit")),
                on=KEYS,
                how="left",
                validate="1:1",
            ).with_columns(pl.col("source_hit").fill_null(False))
        else:
            rows = rows.with_columns(pl.lit(False).alias("source_hit"))
        target_outputs.append(
            rows.with_columns(pl.lit(name).alias("variant"), pl.lit(day).alias("day"))
        )
        for scope, predicate in scopes.items():
            selected = rows.filter(predicate)
            if not selected.height:
                continue
            metrics = (
                selected.group_by("request_id", "user_id")
                .agg(
                    pl.len().alias("goals"),
                    pl.col("hit").sum().alias("hits"),
                    pl.col("hit").mean().alias("recall"),
                    pl.col("base_hit").mean().alias("baseline_recall"),
                    pl.col("source_hit").mean().alias("source_recall"),
                    (pl.col("hit") & ~pl.col("base_hit")).sum().alias("added_targets"),
                    (~pl.col("hit") & pl.col("base_hit")).sum().alias("lost_targets"),
                    (pl.col("hit") & ~pl.col("base_any")).sum().alias("novel_retained"),
                    (pl.col("source_hit") & ~pl.col("base_any")).sum().alias("novel_source"),
                )
                .with_columns((pl.col("recall") - pl.col("baseline_recall")).alias("delta"))
            )
            metrics = metrics.with_columns(
                pl.Series(
                    "oracle",
                    discount[np.minimum(metrics["hits"].to_numpy(), 10)]
                    / discount[np.minimum(metrics["goals"].to_numpy(), 10)],
                )
            )
            outputs.append(
                metrics.with_columns(
                    pl.lit(day).alias("day"),
                    pl.lit(name).alias("variant"),
                    pl.lit(scope).alias("scope"),
                )
            )
    pl.concat(outputs).write_parquet(root / "query_metrics.parquet")
    pl.concat(target_outputs).write_parquet(root / "target_metrics.parquet")
    write_json(
        root / "evaluation.complete.json",
        {
            "day": day,
            "targets": targets.height,
            "baseline_top300_verified": True,
            "control_read": False,
        },
    )
    print(f"Evaluated day={day}", flush=True)


def summarize() -> None:
    cfg = config()
    root = Path(cfg["output_dir"])
    frames = [
        pl.read_parquet(root / str(day) / "query_metrics.parquet").with_columns(
            pl.lit("rolling" if day in cfg["rolling_days"] else "validation").alias("split")
        )
        for day in cfg["rolling_days"] + cfg["validation_days"]
    ]
    metrics = pl.concat(frames)
    rows = [
        {
            **{key: group[key][0] for key in ["split", "scope", "variant"]},
            **interval(group, "delta"),
            "recall": group["recall"].mean(),
            "oracle": group["oracle"].mean(),
            "source_recall": group["source_recall"].mean(),
            **{
                name: int(group[name].sum())
                for name in ["added_targets", "lost_targets", "novel_retained", "novel_source"]
            },
        }
        for group in metrics.partition_by("split", "scope", "variant")
    ]
    summary = pl.DataFrame(rows)
    summary.write_csv(root / "summary.csv")
    metrics.group_by("day", "split", "scope", "variant").agg(
        pl.len().alias("queries"),
        pl.col("recall", "delta", "source_recall").mean(),
        pl.col("novel_retained", "added_targets", "lost_targets").sum(),
    ).write_csv(root / "daily_summary.csv")
    costs = []
    for day in cfg["rolling_days"] + cfg["validation_days"]:
        metadata = json.loads(
            (root / str(day) / "sources.complete.json").read_text(encoding="utf-8")
        )
        costs.extend(
            {
                "day": day,
                "variant": name,
                "seconds": seconds,
                "peak_process_rss_bytes": metadata["cost"]["peak_process_rss_bytes"],
                "input_rows": metadata["input_rows"],
            }
            for name, seconds in metadata["variant_seconds"].items()
        )
    pl.DataFrame(costs).write_csv(root / "costs.csv")
    # Select on earlier retrieval cutoffs only; validation confirms that one choice.
    ranked = summary.filter(
        (pl.col("split") == "rolling")
        & (pl.col("scope") == "all")
        & pl.col("variant").is_in(VARIANTS)
    ).sort("query_mean", descending=True)
    chosen = ranked["variant"][0]

    def row(split: str, scope: str, variant: str) -> dict:
        return summary.filter(
            (pl.col("split") == split) & (pl.col("scope") == scope) & (pl.col("variant") == variant)
        ).row(0, named=True)

    conditions = {
        "rolling_net_positive": row("rolling", "all", chosen)["query_mean"] > 0,
        "rolling_above_daily_vote": row("rolling", "all", chosen)["recall"]
        > row("rolling", "all", "daily_vote")["recall"],
        "rolling_sparse_positive": row("rolling", "sparse", chosen)["query_mean"] > 0,
        "validation_net_positive": row("validation", "all", chosen)["query_mean"] > 0,
        "validation_sparse_positive": row("validation", "sparse", chosen)["query_mean"] > 0,
        "validation_novel_retained": row("validation", "all", chosen)["novel_retained"] > 0,
    }
    delta_control = []
    for split in ["rolling", "validation"]:
        a = metrics.filter(
            (pl.col("split") == split)
            & (pl.col("scope") == "all")
            & (pl.col("variant") == "daily_vote")
        ).select("request_id", pl.col("recall").alias("daily"))
        b = (
            metrics.filter(
                (pl.col("split") == split)
                & (pl.col("scope") == "all")
                & (pl.col("variant") == chosen)
            )
            .join(a, on="request_id", validate="1:1")
            .with_columns((pl.col("recall") - pl.col("daily")).alias("vs_daily"))
        )
        delta_control.append({"split": split, **interval(b, "vs_daily")})
    write_json(
        root / "retrieval_gate.json",
        {
            "chosen_on_rolling": chosen,
            "conditions": conditions,
            "passes": all(conditions.values()),
            "chosen_vs_daily_vote": delta_control,
            "ranker_refit": (
                "pending only if gate passes; new candidates require dated feature coverage"
            ),
            "control_read": False,
        },
    )
    print(
        summary.filter((pl.col("split") == "validation") & (pl.col("scope") == "all")).sort(
            "recall", descending=True
        ),
        flush=True,
    )


if __name__ == "__main__":
    for cutoff in config()["rolling_days"] + config()["validation_days"]:
        evaluate_day(cutoff)
    summarize()
