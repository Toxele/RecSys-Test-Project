"""Controlled ordinary/ALS-miss-weighted BPR pilot without touching the CPU study."""

# ruff: noqa: E402
# Thread limits and the deterministic CUDA workspace must precede numerical imports.

from __future__ import annotations

import hashlib
import json
import os
import time
import tomllib
from dataclasses import replace
from pathlib import Path

for _name in ["POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[_name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import polars as pl
import psutil
import torch
from torch.nn import functional as F

from recsys.als_features.factors import KEYS, matrix_path
from recsys.als_features.separation import interval
from recsys.baseline_data import DAY_US
from recsys.baselines.implicit_als.model import fit_market
from recsys.expanded.config import write_json
from recsys.multiday.evaluate import add_source, rank
from recsys.representations.gpu_model import Retriever
from recsys.representations.run import source_path

CONFIG_PATH = Path("configs/experiments/gpu_complementary.toml")
RESEARCH = Path("artifacts/research-v1")


def guard(cfg: dict) -> None:
    if psutil.virtual_memory().available < cfg["minimum_free_ram_gib"] * 1024**3:
        raise MemoryError("GPU pilot stopped to preserve at least 3 GiB free system RAM")


def index(ids: np.ndarray, values: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(ids, values)
    valid = positions < len(ids)
    valid[valid] &= ids[positions[valid]] == values[valid]
    return np.where(valid, positions + 1, 0).astype(np.int64)


def queries(day: int, market: dict | None = None) -> pl.DataFrame:
    frame = pl.scan_parquet(RESEARCH / str(day) / "scored_queries.parquet")
    if market is not None:
        frame = frame.filter(
            (pl.col("microcat_id") == market["microcat_id"])
            & (pl.col("region_id") == market["region_id"])
        )
    return frame.collect()


def targets(day: int, q: pl.DataFrame) -> pl.DataFrame:
    return pl.read_parquet(RESEARCH / str(day) / "targets.parquet").join(
        q.select("request_id"), on="request_id", how="semi"
    )


def select_market(cfg: dict) -> dict:
    parts = []
    for day in cfg["train_days"]:
        q = queries(day)
        parts.append(
            targets(day, q).join(q, on="request_id").group_by("microcat_id", "region_id").len()
        )
    sizes = pl.read_parquet("artifacts/representation-eda-v1/market_sizes.parquet")
    choices = (
        pl.concat(parts)
        .group_by("microcat_id", "region_id")
        .agg(pl.col("len").sum())
        .join(sizes, on=["microcat_id", "region_id"])
        .filter(
            pl.col("market_catalog_items").is_between(
                cfg["market_min_items"], cfg["market_max_items"]
            )
        )
        .sort(["len", "microcat_id", "region_id"], descending=[True, False, False])
    )
    return choices.row(0, named=True)


def dated_inputs(
    day: int, market: dict, users: np.ndarray, items: np.ndarray, cfg: dict
) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, list[set[int]]]:
    q = queries(day, market).sort("request_id")
    t = targets(day, q)
    events = (
        pl.scan_parquet(RESEARCH / str(day) / "user_history.parquet")
        .filter(
            (pl.col("microcat_id") == market["microcat_id"])
            & (pl.col("region_id") == market["region_id"])
            & (pl.col("event_time_offset_us") > (day - 7) * DAY_US)
        )
        .collect()
    )
    if events.height and events["event_time_offset_us"].max() > day * DAY_US:
        raise ValueError("Future event in query context")
    histories = (
        events.group_by("user_id", "item_id")
        .agg(pl.col("event_time_offset_us").max())
        .sort(["user_id", "event_time_offset_us", "item_id"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("item_id").head(cfg["context_items"]))
    )
    contexts = {
        r["user_id"]: index(items, np.asarray(r["item_id"]))
        for r in histories.iter_rows(named=True)
    }
    contacts = (
        pl.scan_parquet("artifacts/temporal-full-v2/first_contacts.parquet")
        .filter(pl.col("first_contact_us") <= day * DAY_US)
        .join(q.select("user_id").unique().lazy(), on="user_id", how="semi")
        .group_by("user_id")
        .agg("item_id")
        .collect()
    )
    blocked = {r["user_id"]: set(r["item_id"]) for r in contacts.iter_rows(named=True)}
    inputs = np.zeros((q.height, cfg["context_items"] + 2), dtype=np.int64)
    inputs[:, 0] = index(users, q["user_id"].to_numpy())
    inputs[:, 1] = index(items, q["anchor_item_id"].to_numpy())
    forbidden = []
    for n, row in enumerate(q.iter_rows(named=True)):
        history = contexts.get(row["user_id"], [])
        inputs[n, 2 : 2 + len(history)] = history
        forbidden.append(blocked.get(row["user_id"], set()) | {row["anchor_item_id"]})
    if t.join(q.select("request_id").with_row_index("qidx"), on="request_id").height != t.height:
        raise ValueError("Target without a query")
    for row in t.join(q.with_row_index("qidx"), on="request_id").iter_rows(named=True):
        if row["item_id"] in forbidden[row["qidx"]]:
            raise ValueError("Target is an anchor or previously contacted item")
    return q, t, inputs, forbidden


def selected_base(day: int, q: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for name in ["fixed", "popularity", "covisitation", "personalized", "implicit_als"]:
        frame = pl.scan_parquet(source_path(day, name)).join(
            q.select("request_id").lazy(), on="request_id", how="semi"
        )
        if name not in ["fixed", "popularity"]:
            frame = frame.filter(pl.col("source") == "model")
        parts.append(frame.select(*KEYS, (1 / (60 + pl.col("rank"))).alias("score")).collect())
    memory = (
        pl.scan_parquet(f"artifacts/integration-v1/{day}/memory.parquet")
        .join(q.select("request_id").lazy(), on="request_id", how="semi")
        .select(*KEYS, (1 / (60 + pl.col("memory_rank"))).alias("score"))
        .collect()
    )
    full = (
        pl.concat([*parts, memory], how="vertical_relaxed")
        .group_by(KEYS)
        .agg(pl.col("score").sum())
    )
    frozen = (
        pl.scan_parquet(f"artifacts/integration-v1/{day}/pool_als_1.parquet")
        .join(q.select("request_id").lazy(), on="request_id", how="semi")
        .select(*KEYS, pl.col("score").alias("frozen"))
        .collect()
    )
    full = (
        full.join(frozen, on=KEYS, how="left")
        .with_columns(pl.coalesce("frozen", "score").alias("score"))
        .drop("frozen")
    )
    seven = (
        pl.scan_parquet(f"artifacts/multiday-v1/{day}/window7.parquet")
        .join(q.select("request_id").lazy(), on="request_id", how="semi")
        .collect()
    )
    full = add_source(full, seven, 60, 100000)
    expected = (
        pl.scan_parquet(f"artifacts/multiday-v1/{day}/window7_pool300.parquet")
        .join(q.select("request_id").lazy(), on="request_id", how="semi")
        .select(*KEYS, pl.col("rank").cast(pl.Int64))
        .collect()
        .sort("request_id", "rank")
    )
    if not rank(full).select(*KEYS, "rank").sort("request_id", "rank").equals(expected):
        raise ValueError("Selected-market reconstruction differs from the frozen seven-day Top300")
    return full


def predict(
    model: Retriever,
    inputs: np.ndarray,
    q: pl.DataFrame,
    items: np.ndarray,
    forbidden: list[set[int]],
    cfg: dict,
) -> pl.DataFrame:
    outputs = []
    model.eval()
    with torch.no_grad():
        vectors = model.item_vectors(torch.arange(1, len(items) + 1, device="cuda"))
        for start in range(0, q.height, 32):
            guard(cfg)
            end = min(start + 32, q.height)
            scores = model.encode(torch.as_tensor(inputs[start:end], device="cuda")) @ vectors.T
            scores = scores.cpu().numpy()
            for offset, row in enumerate(q.slice(start, end - start).iter_rows(named=True)):
                blocked = index(items, np.asarray(list(forbidden[start + offset]), dtype=np.int64))
                scores[offset, blocked[blocked > 0] - 1] = -np.inf
                # Stable item-ID tie ordering also handles unknown zero-initialized items.
                order = np.argsort(-scores[offset], kind="stable")[:100]
                order = order[np.isfinite(scores[offset, order])]
                outputs.extend(
                    (row["request_id"], int(items[i]), rank_ + 1) for rank_, i in enumerate(order)
                )
            time.sleep(0.01)
    return pl.DataFrame(
        outputs,
        schema=[("request_id", pl.String), ("item_id", pl.Int64), ("rank", pl.Int64)],
        orient="row",
    )


def evaluate(
    variant: str, model: Retriever, validation: list, items: np.ndarray, cfg: dict, root: Path
) -> pl.DataFrame:
    rows = []
    for day, q, t, inputs, forbidden, base in validation:
        predictions = predict(model, inputs, q, items, forbidden, cfg)
        predictions.write_parquet(root / f"{variant}_{day}_top100.parquet")
        updated = add_source(base, predictions, 60, 300)
        result = t.with_columns(pl.col("item_id").cast(pl.Int64))
        for name, pool in [("source", predictions), ("base", rank(base)), ("updated", updated)]:
            result = result.join(
                pool.select(KEYS).with_columns(pl.lit(True).alias(name)), on=KEYS, how="left"
            ).with_columns(pl.col(name).fill_null(False))
        result = result.join(q.select("request_id", "user_id"), on="request_id")
        rows.append(
            result.group_by("request_id", "user_id")
            .agg(
                pl.col("source").mean().alias("source_recall100"),
                pl.col("base").mean().alias("base_recall300"),
                pl.col("updated").mean().alias("recall300"),
                (pl.col("updated") & ~pl.col("base")).sum().alias("added"),
                (~pl.col("updated") & pl.col("base")).sum().alias("lost"),
                pl.len().alias("goals"),
            )
            .with_columns(pl.lit(day).alias("day"))
        )
    return pl.concat(rows).with_columns(
        (pl.col("recall300") - pl.col("base_recall300")).alias("delta"),
        pl.lit(variant).alias("variant"),
    )


def run() -> None:
    cfg = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if cfg["train_days"] != list(range(-16, -8)) or cfg["validation_days"] != [-8, -7]:
        raise ValueError("Pilot dates changed")
    root = Path(cfg["output_dir"])
    root.mkdir(exist_ok=True, parents=True)
    if (root / "complete.json").exists():
        raise FileExistsError("Completed pilot already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    guard(cfg)
    market = select_market(cfg)
    write_json(
        root / "contract.json",
        {
            "config": cfg,
            "market": market,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "selection": "highest training goal count among markets of 1000..100000 catalog items",
            "files": {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [CONFIG_PATH, Path(__file__), Path(__file__).with_name("gpu_model.py")]
            },
            "controls_read": False,
        },
    )
    print(f"Selected training-only market: {market}", flush=True)
    init_day = cfg["initialization_day"]
    path, markets, classic, _ = matrix_path(init_day, queries(init_day))
    market_id = markets.filter(
        (pl.col("microcat_id") == market["microcat_id"])
        & (pl.col("region_id") == market["region_id"])
    )["market_id"].item()
    matrix = pl.scan_parquet(path).filter(pl.col("market_id") == market_id).collect()
    assert matrix["last_us"].max() <= init_day * DAY_US
    users, als_items, als = fit_market(matrix, init_day, replace(classic, threads=1))
    catalog = (
        pl.scan_parquet("dataset/public_dataset/catalog.parquet")
        .filter(
            (pl.col("microcat_id") == market["microcat_id"])
            & (pl.col("region_id") == market["region_id"])
        )
        .select("item_id")
        .collect()
    )
    items = np.sort(catalog["item_id"].unique().to_numpy()).astype(np.int64)
    initial_users = np.vstack([np.zeros((1, cfg["dimensions"]), np.float32), als.user_factors])
    initial_items = np.zeros((len(items) + 1, cfg["dimensions"]), np.float32)
    present = index(items, als_items)
    initial_items[present[present > 0]] = als.item_factors[present > 0]
    del als, matrix
    rng = np.random.default_rng(cfg["seed"])
    xparts, pparts, nparts, wparts = [], [], [], []
    train_days = []
    for day in cfg["train_days"]:
        guard(cfg)
        q, t, inputs, forbidden = dated_inputs(day, market, users, items, cfg)
        native = (
            pl.scan_parquet(source_path(day, "implicit_als"))
            .filter((pl.col("source") == "model") & (pl.col("rank") <= 100))
            .select(KEYS)
            .collect()
            .with_columns(pl.lit(True).alias("found"))
        )
        pairs = t.join(q.select("request_id").with_row_index("qidx"), on="request_id")
        pairs = pairs.join(native, on=KEYS, how="left").with_columns(
            pl.col("found").fill_null(False)
        )
        positive = index(items, pairs["item_id"].to_numpy())
        if (positive == 0).any():
            raise ValueError("Training label absent from the active catalog")
        siblings = {
            k[0]: set(v["item_id"].to_list())
            for k, v in t.partition_by("request_id", as_dict=True).items()
        }
        negatives = np.empty((pairs.height, cfg["negatives"]), dtype=np.int64)
        for n, row in enumerate(pairs.iter_rows(named=True)):
            excluded = forbidden[row["qidx"]] | siblings[row["request_id"]]
            filled = []
            while len(filled) < cfg["negatives"]:
                candidates = rng.integers(1, len(items) + 1, cfg["negatives"] * 2)
                filled.extend(int(i) for i in candidates if items[i - 1] not in excluded)
            negatives[n] = filled[: cfg["negatives"]]
        xparts.append(inputs[pairs["qidx"].to_numpy()])
        pparts.append(positive)
        nparts.append(negatives)
        wparts.append(
            np.where(pairs["found"].to_numpy(), 1.0, cfg["missed_weight"]).astype(np.float32)
        )
        train_days.append(
            {"day": day, "positives": pairs.height, "als_missed": int((~pairs["found"]).sum())}
        )
    x, p, negatives, weights = [np.concatenate(v) for v in [xparts, pparts, nparts, wparts]]
    weights /= weights.mean()
    np.savez_compressed(
        root / "training_arrays.npz",
        x=x,
        positive=p,
        negatives=negatives,
        weights=weights,
        user_ids=users,
        item_ids=items,
    )
    write_json(
        root / "training.json",
        {
            "days": train_days,
            "users": len(users),
            "catalog_items": len(items),
            "als_items": len(als_items),
            "pairs": len(p),
            "same_samples_sha256": hashlib.sha256(
                x.tobytes() + p.tobytes() + negatives.tobytes()
            ).hexdigest(),
        },
    )
    validation = []
    coverage = []
    for day in cfg["validation_days"]:
        q, t, inputs, forbidden = dated_inputs(day, market, users, items, cfg)
        coverage.append(
            {
                "day": day,
                "queries": q.height,
                "positive_queries": t["request_id"].n_unique(),
                "goals": t.height,
                "targets_with_initial_als": int(
                    (index(als_items, t["item_id"].to_numpy()) > 0).sum()
                ),
                "known_users": int((inputs[:, 0] > 0).sum()),
            }
        )
        validation.append((day, q, t, inputs, forbidden, selected_base(day, q)))
    write_json(root / "validation_coverage.json", coverage)
    print(f"Prepared {len(p)} training pairs, coverage={coverage}", flush=True)
    gpu_x, gpu_p, gpu_n, gpu_w = [
        torch.as_tensor(a, device="cuda") for a in [x, p, negatives, weights]
    ]
    metrics, training_log = [], []
    initial = Retriever(initial_users.copy(), initial_items.copy()).cuda()
    torch.save(initial.state_dict(), root / "initial.pt")
    state = {k: v.detach().clone() for k, v in initial.state_dict().items()}
    metrics.append(evaluate("initial", initial, validation, items, cfg, root))
    for variant in ["ordinary_bpr", "weighted_bpr"]:
        guard(cfg)
        model = Retriever(initial_users.copy(), initial_items.copy()).cuda()
        model.load_state_dict(state)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4
        )
        order_rng = np.random.default_rng(cfg["seed"])
        for epoch in range(cfg["epochs"]):
            model.train()
            losses = []
            for start in range(0, len(p), cfg["batch_size"]):
                guard(cfg)
                if start == 0:
                    order = order_rng.permutation(len(p))
                batch = torch.as_tensor(order[start : start + cfg["batch_size"]], device="cuda")
                encoded = model.encode(gpu_x[batch])
                positive_score = (encoded * model.item_vectors(gpu_p[batch])).sum(-1)
                negative_score = (encoded[:, None] * model.item_vectors(gpu_n[batch])).sum(-1)
                loss = F.softplus(
                    (negative_score - positive_score[:, None]) / cfg["temperature"]
                ).mean(-1)
                if variant == "weighted_bpr":
                    loss = loss * gpu_w[batch]
                loss = loss.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())
                time.sleep(0.01)
            training_log.append(
                {
                    "variant": variant,
                    "epoch": epoch + 1,
                    "loss": float(np.mean(losses)),
                    "rss_bytes": psutil.Process().memory_info().rss,
                    "free_ram_bytes": psutil.virtual_memory().available,
                    "gpu_allocated_bytes": torch.cuda.memory_allocated(),
                }
            )
            print(f"{variant} epoch={epoch + 1}: loss={np.mean(losses):.5f}", flush=True)
        torch.save(model.state_dict(), root / f"{variant}.pt")
        metrics.append(evaluate(variant, model, validation, items, cfg, root))
        del model, optimizer
        torch.cuda.empty_cache()
    result = pl.concat(metrics)
    result.write_parquet(root / "query_metrics.parquet")
    pl.DataFrame(training_log).write_csv(root / "training_curve.csv")
    summaries = []
    for (variant,), group in result.partition_by("variant", as_dict=True).items():
        summaries.append(
            {
                "variant": variant,
                "source_recall100": group["source_recall100"].mean(),
                "base_recall300": group["base_recall300"].mean(),
                "recall300": group["recall300"].mean(),
                "added": int(group["added"].sum()),
                "lost": int(group["lost"].sum()),
                **interval(group, "delta"),
            }
        )
    pl.DataFrame(summaries).write_csv(root / "comparison.csv")
    a = result.filter(pl.col("variant") == "ordinary_bpr")
    b = result.filter(pl.col("variant") == "weighted_bpr")
    paired = b.join(
        a.select("request_id", pl.col("recall300").alias("ordinary_recall300")),
        on="request_id",
        validate="1:1",
    ).with_columns((pl.col("recall300") - pl.col("ordinary_recall300")).alias("weighted_delta"))
    write_json(root / "weighted_vs_ordinary.json", interval(paired, "weighted_delta"))
    write_json(
        root / "complete.json",
        {
            "seconds": time.perf_counter() - started,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "scope": "single training-selected market, rolling validation only",
            "controls_read": False,
        },
    )
    print(json.dumps(summaries, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
