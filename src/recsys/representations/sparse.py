from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from recsys.als_features.factors import FEATURES, KEYS, matrix_path, similarities
from recsys.als_features.separation import interval
from recsys.baseline_data import DAY_US
from recsys.expanded.config import write_json
from recsys.representations.run import MARKET, source_path

ROOT = Path("artifacts/sparse-coverage-v1")


def shared_users(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersect sorted unique IDs without scanning a large popular-item audience."""
    if len(a) > len(b):
        a, b = b, a
    positions = np.searchsorted(b, a)
    valid = positions < len(b)
    valid[valid] &= b[positions[valid]] == a[valid]
    return a[valid]


def seeds(events: pl.DataFrame, q: pl.DataFrame, day: int) -> pl.DataFrame:
    cutoff = day * DAY_US
    if events["event_time_offset_us"].max() > cutoff:
        raise ValueError("Future seed event")
    recent = events.filter(
        (pl.col("event_type") == "view") & (pl.col("event_time_offset_us") > cutoff - 14 * DAY_US)
    )
    recent = recent.group_by(*MARKET, "item_id").agg(
        pl.col("event_time_offset_us").max().alias("last_view")
    )
    recent = recent.join(q.select("request_id", "market_id", *MARKET), on=MARKET).select(
        "request_id", "market_id", "item_id", "last_view", pl.lit(0).alias("anchor")
    )
    anchors = q.select(
        "request_id",
        "market_id",
        pl.col("anchor_item_id").alias("item_id"),
        pl.col("anchor_view_offset_us").alias("last_view"),
        pl.lit(1).alias("anchor"),
    )
    return (
        pl.concat([recent, anchors], how="vertical_relaxed")
        .group_by("request_id", "market_id", "item_id")
        .agg(pl.col("last_view", "anchor").max())
        .sort(
            ["request_id", "anchor", "last_view", "item_id"], descending=[False, True, True, False]
        )
        .group_by("request_id", maintain_order=True)
        .head(20)
    )


def graph_paths(
    targets: pl.DataFrame, seed_frame: pl.DataFrame, edges: pl.DataFrame
) -> pl.DataFrame:
    audiences = {
        (int(row["market_id"]), int(row["item_id"])): np.asarray(row["users"], dtype=np.int32)
        for row in edges.group_by("market_id", "item_id")
        .agg(pl.col("user_id").unique().sort().alias("users"))
        .iter_rows(named=True)
    }
    profiles = {
        row["request_id"]: row["items"]
        for row in seed_frame.group_by("request_id")
        .agg(pl.col("item_id").alias("items"))
        .iter_rows(named=True)
    }
    empty = np.array([], dtype=np.int32)
    rows = []
    for row in targets.select(*KEYS, "user_id", "market_id").iter_rows(named=True):
        market, item, user = int(row["market_id"]), int(row["item_id"]), int(row["user_id"])
        audience = audiences.get((market, item), empty)
        others = audience[audience != user]
        bridges: set[int] = set()
        linked_seeds = 0
        for seed in profiles.get(row["request_id"], []):
            if seed == item:
                continue
            shared = shared_users(others, audiences.get((market, int(seed)), empty))
            if len(shared):
                linked_seeds += 1
                bridges.update(shared.tolist())
        rows.append(
            {
                **{k: row[k] for k in KEYS},
                "matrix_users": len(audience),
                "bridge_users": len(bridges),
                "linked_seeds": linked_seeds,
            }
        )
    return pl.DataFrame(rows)


def score_status() -> pl.Expr:
    return (
        pl.when(pl.col("matrix_users") == 0)
        .then(pl.lit("no_item_in_matrix"))
        .when(~pl.col("user_in_matrix"))
        .then(pl.lit("no_user_in_matrix"))
        .when(pl.col(FEATURES[2]) == 0)
        .then(pl.lit("factor_not_persisted"))
        .when(pl.col("native_count") < 100)
        .then(pl.lit("no_full_top100_boundary"))
        .when(pl.col("gap_to_native100").abs() <= 1e-4)
        .then(pl.lit("near_top100_boundary"))
        .when(pl.col("gap_to_native100") < 0)
        .then(pl.lit("below_top100_boundary"))
        .otherwise(pl.lit("above_boundary_audit"))
        .alias("score_status")
    )


def run() -> None:
    ROOT.mkdir(exist_ok=True, parents=True)
    context = pl.read_parquet("artifacts/representation-eda-v1/als_target_sources.parquet")
    parts, recalls = [], []
    for day in [-4, -3]:
        directory = Path("artifacts/full-als-v1") / str(day)
        q = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
        matrix, markets, _, _ = matrix_path(day, q)
        q = q.join(markets, on=["microcat_id", "region_id"], validate="m:1")
        targets = context.filter(pl.col("day") == day).join(
            q.select("request_id", "market_id"), on="request_id", validate="m:1"
        )
        seed_frame = seeds(
            pl.read_parquet(Path("artifacts/research-v1") / str(day) / "user_history.parquet"),
            q,
            day,
        )
        ids = pl.concat(
            [seed_frame.select("item_id"), targets.select("item_id")], how="vertical_relaxed"
        ).unique()
        edges = (
            pl.scan_parquet(matrix)
            .select("market_id", "item_id", "user_id")
            .join(ids.lazy(), on="item_id", how="semi")
            .unique()
            .collect()
        )
        print(f"Graph day={day}: {edges.height} dated edges", flush=True)
        paths = graph_paths(targets, seed_frame, edges)
        del edges
        users = pl.read_parquet(directory / "users.parquet")
        values = similarities(
            q,
            targets.select(KEYS),
            markets,
            users,
            pl.read_parquet(directory / "items.parquet"),
            50000,
        )
        targets = targets.join(paths, on=KEYS, validate="1:1").join(values, on=KEYS, validate="1:1")
        user_flags = (
            q.select("request_id", "market_id", "user_id")
            .join(
                users.select("market_id", "user_id").with_columns(
                    pl.lit(True).alias("user_in_matrix")
                ),
                on=["market_id", "user_id"],
                how="left",
                validate="m:1",
            )
            .select("request_id", pl.col("user_in_matrix").fill_null(False))
        )
        native = pl.read_parquet(source_path(day, "implicit_als")).filter(
            pl.col("source") == "model"
        )
        boundary = native.group_by("request_id").agg(
            pl.len().alias("native_count"),
            pl.col("score").min().alias("native100_score"),
            pl.col("score").max().alias("native_best_score"),
        )
        targets = (
            targets.join(user_flags, on="request_id", validate="m:1")
            .join(boundary, on="request_id", how="left", validate="m:1")
            .with_columns(pl.col("native_count").fill_null(0))
        )
        targets = targets.with_columns(
            pl.when(pl.col(FEATURES[2]) == 1)
            .then(pl.col(FEATURES[0]) - pl.col("native100_score"))
            .otherwise(None)
            .alias("gap_to_native100")
        ).with_columns(score_status())
        targets = targets.with_columns(
            (
                pl.col("gap_to_native100")
                / (pl.col("native_best_score") - pl.col("native100_score")).replace(0, None)
            ).alias("relative_gap_to_native100")
        )
        if targets.filter(
            ~pl.col("found_als") & (pl.col("score_status") == "above_boundary_audit")
        ).height:
            raise ValueError("Eligible target scores above the ALS boundary but is not retrieved")
        parts.append(targets)
        for k in [10, 20, 50, 100]:
            hits = (
                native.filter(pl.col("rank") <= k)
                .select(KEYS)
                .with_columns(pl.lit(1).alias("hit_k"))
            )
            query = (
                targets.select(*KEYS, "user_id")
                .join(hits, on=KEYS, how="left", validate="1:1")
                .with_columns(pl.col("hit_k").fill_null(0))
                .group_by("request_id", "user_id")
                .agg(pl.col("hit_k").mean())
            )
            recalls.append({"day": day, "k": k, **interval(query, "hit_k")})
        print(f"Completed sparse audit day={day}", flush=True)
    targets = pl.concat(parts)
    targets.write_parquet(ROOT / "targets.parquet")
    unfound = targets.filter(pl.col("reason") == "not_found_known")
    unfound.group_by("day", "score_status").agg(
        pl.len().alias("pairs"), (pl.col("bridge_users") > 0).sum().alias("with_bridge")
    ).write_csv(ROOT / "score_status.csv")
    targets.group_by("reason").agg(
        pl.len().alias("pairs"),
        (pl.col("bridge_users") > 0).sum().alias("with_bridge"),
        pl.col("bridge_users", "linked_seeds").median(),
    ).write_csv(ROOT / "graph_paths.csv")
    pl.DataFrame(recalls).write_csv(ROOT / "native_recall_depth.csv")
    known = targets.filter(
        (pl.col("target_type") != "no_events") & (pl.col("matrix_users") > 0)
    ).with_columns(
        pl.when(pl.col("matrix_users") <= 5)
        .then(pl.lit("1_1_5"))
        .when(pl.col("matrix_users") < 20)
        .then(pl.lit("2_6_19"))
        .otherwise(pl.lit("3_20plus"))
        .alias("audience_bin")
    )
    market = known.group_by("day", "market_id", "audience_bin").agg(
        pl.len().alias("pairs"), pl.col("found_als").mean().alias("found_share")
    )
    eligible = (
        market.filter(pl.col("pairs") >= 5)
        .group_by("day", "market_id")
        .len()
        .filter(pl.col("len") == 3)
        .select("day", "market_id")
    )
    controlled = market.join(eligible, on=["day", "market_id"], how="semi")
    controlled.write_csv(ROOT / "within_market_audience.csv")
    write_json(
        ROOT / "complete.json",
        {
            "target_pairs": targets.height,
            "unfound_known_pairs": unfound.height,
            "unfound_with_item_in_matrix": unfound.filter(pl.col("matrix_users") > 0).height,
            "unfound_with_bridge": unfound.filter(pl.col("bridge_users") > 0).height,
            "unfound_score_available": unfound.filter(pl.col(FEATURES[2]) == 1).height,
            "scope": (
                "same dated market matrix, latest 20 viewed items including anchor, "
                "exclude self user and target item as seed"
            ),
            "full_native_topk_available": [10, 20, 50, 100],
            "als_refits": 0,
            "control_read": False,
        },
    )


if __name__ == "__main__":
    run()
