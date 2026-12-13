from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from recsys.baseline_data import DAY_US, FEATURE_SETS
from recsys.benchmarks.training import sample_negatives
from recsys.expanded.config import write_json
from recsys.expanded.resources import measure
from recsys.integration.data import CHEAP_COLUMNS, Data, load_config
from recsys.multiday.evaluate import add_source, base_pool
from recsys.transitions.graph import KEYS, consecutive_views, fit, pair_features, retrieve


def prepare_edges(cfg: dict) -> None:
    root = Path(cfg["output_dir"])
    wanted = pl.concat(
        [
            pl.read_parquet(
                Path("artifacts/research-v1") / str(day) / "scored_queries.parquet",
                columns=["anchor_item_id"],
            )
            for day in cfg["train_days"] + cfg["validation_days"]
        ]
    ).unique()
    for part in range(cfg["partitions"]):
        directory = root / "edges"
        directory.mkdir(exist_ok=True, parents=True)
        path = directory / f"{part}.parquet"
        marker = path.with_suffix(".json")
        if marker.exists() and path.exists():
            continue
        with measure(root, "ordered_view_edges", part=part):
            views = (
                pl.scan_parquet("dataset/public_dataset/history.parquet")
                .filter(
                    (pl.col("event_type") == "view")
                    & (pl.col("event_time_offset_us") <= max(cfg["validation_days"]) * DAY_US)
                    & (pl.col("user_id").hash(seed=cfg["seed"]) % cfg["partitions"] == part)
                )
                .select("user_id", "item_id", "event_time_offset_us")
                .collect()
            )
            count = views.height
            edges = consecutive_views(views, cfg["session_minutes"])
            del views
            left = edges.join(
                wanted.rename({"anchor_item_id": "from_item"}), on="from_item", how="semi"
            )
            right = edges.join(
                wanted.rename({"anchor_item_id": "item_id"}), on="item_id", how="semi"
            )
            kept = pl.concat([left, right]).unique()
            kept.write_parquet(path)
            write_json(
                marker, {"views": count, "adjacent_edges": edges.height, "kept_edges": kept.height}
            )
        print(f"Edges {part + 1}/{cfg['partitions']}: {kept.height} relevant pairs", flush=True)


def base_frame(day: int, training: bool, data: Data, reference: dict) -> pl.DataFrame:
    from recsys.als_features.factors import FEATURES as ALS_FEATURES

    targets = pl.read_parquet(data.raw.legacy / str(day) / "targets.parquet")
    frame = (
        data.pool(day, "als", True, 300)
        .select(*KEYS, pl.col("score").alias("retrieval_score"), *CHEAP_COLUMNS[1:])
        .join(targets.with_columns(pl.lit(1).alias("label")), on=KEYS, how="left")
        .with_columns(pl.col("label").fill_null(0))
    )
    if training:
        frame = frame.join(targets.select("request_id").unique(), on="request_id", how="semi")
        frame = sample_negatives(frame, data.cfg["negative_count"], 42, hard=False)
    original_rows = frame.height
    result = (
        frame.join(
            pl.read_parquet(data.root / str(day) / "lookup_als.parquet").select(
                *KEYS, *FEATURE_SETS["no_week"]
            ),
            on=KEYS,
            validate="1:1",
        )
        .join(
            pl.read_parquet(Path("artifacts/full-als-v1") / str(day) / "features.parquet").select(
                *KEYS, *ALS_FEATURES
            ),
            on=KEYS,
            validate="1:1",
        )
        .select(*KEYS, "label", *reference["columns"])
    )
    if result.height != original_rows:
        raise ValueError("Fixed Top-300 feature rows changed")
    return result


def prepare_day(cfg: dict, day: int) -> None:
    root = Path(cfg["output_dir"])
    directory = root / str(day)
    if (directory / "prepared.complete.json").exists():
        return
    directory.mkdir(exist_ok=True, parents=True)
    reference = json.loads(Path("artifacts/full-als-v1/model/model.json").read_text())
    q = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
    anchors = q.select(pl.col("anchor_item_id").alias("from_item")).unique()
    with measure(root, "fit_dated_graph", day=day):
        edges = (
            pl.scan_parquet(root / "edges/*.parquet")
            .filter(
                (pl.col("event_time_offset_us") <= day * DAY_US)
                & (pl.col("from_us") > (day - cfg["window_days"]) * DAY_US)
            )
            .collect()
        )
        edges = pl.concat(
            [
                edges.join(anchors, on="from_item", how="semi"),
                edges.join(anchors.rename({"from_item": "item_id"}), on="item_id", how="semi"),
            ]
        ).unique()
        graph = fit(edges, day, cfg)
        max_input = edges["event_time_offset_us"].max()
        del edges
        graph.write_parquet(directory / "graph.parquet")
    data = Data(load_config())
    with measure(root, "fixed_pool_features", day=day):
        frame = base_frame(day, day in cfg["train_days"], data, reference)
        extra = pair_features(q, frame, graph)
        frame.join(extra, on=KEYS, validate="1:1").write_parquet(directory / "features.parquet")
    if day in cfg["validation_days"]:
        contacts = (
            pl.scan_parquet("artifacts/temporal-full-v2/first_contacts.parquet")
            .filter(pl.col("first_contact_us") <= day * DAY_US)
            .select("user_id", "item_id")
            .join(q.select("user_id").unique().lazy(), on="user_id", how="semi")
            .collect()
        )
        source = retrieve(q, graph, data.raw.catalog, contacts, cfg)
        source.write_parquet(directory / "source.parquet")
        evaluate_retrieval(cfg, day, q, source)
    write_json(
        directory / "prepared.complete.json",
        {
            "day": day,
            "queries": q.height,
            "feature_rows": frame.height,
            "graph_pairs": graph.height,
            "max_input_us": max_input,
        },
    )
    print(f"Prepared day={day}: {frame.height} rows, {graph.height} directed links", flush=True)


def evaluate_retrieval(cfg: dict, day: int, q: pl.DataFrame, source: pl.DataFrame) -> None:
    directory = Path(cfg["output_dir"]) / str(day)
    targets = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "targets.parquet")
    base = base_pool(day)
    old = base.sort("request_id", "score", "item_id", descending=[False, True, False])
    old = old.group_by("request_id", maintain_order=True).head(300)
    updated = add_source(base, source, 60, 300)
    targets = targets.join(q.select("request_id", "user_id"), on="request_id", validate="m:1")
    for name, pool in [
        ("baseline", old),
        ("directed", source),
        ("updated", updated),
        (
            "unbudgeted_union",
            pl.concat([old.select(KEYS), source.select(KEYS)], how="vertical_relaxed").unique(),
        ),
    ]:
        targets = targets.join(
            pool.select(KEYS).with_columns(pl.lit(True).alias(name)),
            on=KEYS,
            how="left",
            validate="1:1",
        ).with_columns(pl.col(name).fill_null(False))
    targets.write_parquet(directory / "retrieval_targets.parquet")
    metrics = targets.group_by("request_id", "user_id").agg(
        pl.len().alias("goals"),
        *[
            pl.col(name).mean().alias(name)
            for name in ["baseline", "directed", "updated", "unbudgeted_union"]
        ],
        (pl.col("updated") & ~pl.col("baseline")).sum().alias("added"),
        (pl.col("baseline") & ~pl.col("updated")).sum().alias("lost"),
    )
    metrics.write_parquet(directory / "retrieval_metrics.parquet")
    write_json(
        directory / "retrieval.json",
        {
            "day": day,
            "positive_queries": metrics.height,
            "source_queries": source["request_id"].n_unique(),
            **{
                name: metrics[name].mean()
                for name in ["baseline", "directed", "updated", "unbudgeted_union"]
            },
            "added_targets": metrics["added"].sum(),
            "lost_targets": metrics["lost"].sum(),
        },
    )
