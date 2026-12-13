"""A 2x2 BPR ablation reusing the completed single-market GPU pilot."""

# ruff: noqa: E402
# Numerical-library limits must be set before imports in a detached Windows worker.
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import tomllib
from pathlib import Path

for _name in ["POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[_name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import polars as pl
import psutil
import torch
from torch.nn import functional as F

from recsys.als_features.separation import interval
from recsys.baseline_data import DAY_US
from recsys.expanded.config import write_json
from recsys.representations.gpu_model import Retriever
from recsys.representations.gpu_pilot import (
    KEYS,
    dated_inputs,
    evaluate,
    guard,
    index,
    queries,
    selected_base,
    targets,
)

CONFIG_PATH = Path("configs/experiments/gpu_hard_negatives.toml")


def mixed_negatives(
    parent: Path, market: dict, cfg: dict, follow: dict, arrays: dict
) -> tuple[np.ndarray, list[dict]]:
    """Keep the first random half and replace the second with dated retrieval negatives."""
    items, users = arrays["item_ids"], arrays["user_ids"]
    output = arrays["negatives"].copy()
    random_count = cfg["negatives"] - follow["hard_negatives"]
    rng = np.random.default_rng(follow["seed"])
    offset, summary = 0, []
    daily = json.loads((parent / "training.json").read_text())["days"]
    for stats in daily:
        guard(cfg)
        day, count = stats["day"], stats["positives"]
        q = queries(day, market)
        t = targets(day, q)
        x = arrays["x"][offset : offset + count]
        if (x[:, :2] == 0).any():
            raise ValueError("Training query identity cannot be recovered exactly")
        pairs = (
            pl.DataFrame(
                {
                    "row": np.arange(count),
                    "user_id": users[x[:, 0] - 1],
                    "anchor_item_id": items[x[:, 1] - 1],
                    "positive": items[arrays["positive"][offset : offset + count] - 1],
                }
            )
            .join(
                q.select("request_id", "user_id", "anchor_item_id"),
                on=["user_id", "anchor_item_id"],
                validate="m:1",
            )
            .sort("row")
        )
        if (
            pairs.height != count
            or pairs.join(t, left_on=["request_id", "positive"], right_on=KEYS).height != count
        ):
            raise ValueError("Saved training rows disagree with dated labels")
        candidates = (
            pl.scan_parquet(f"artifacts/integration-v1/{day}/pool_als_1.parquet")
            .filter(pl.col("rank") <= 300)
            .join(q.select("request_id").lazy(), on="request_id", how="semi")
            .sort("request_id", "rank", "item_id")
            .group_by("request_id", maintain_order=True)
            .agg("item_id")
            .collect()
        )
        pools = {r["request_id"]: r["item_id"] for r in candidates.iter_rows(named=True)}
        siblings = {
            k[0]: set(v["item_id"].to_list())
            for k, v in t.partition_by("request_id", as_dict=True).items()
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
        hard_draws, fallbacks, distinct = 0, 0, []
        for n, row in enumerate(pairs.iter_rows(named=True)):
            excluded = (
                blocked.get(row["user_id"], set())
                | siblings[row["request_id"]]
                | {row["anchor_item_id"]}
            )
            random_ids = items[output[offset + n, :random_count] - 1]
            eligible = np.asarray(
                [
                    i
                    for i in pools.get(row["request_id"], [])
                    if i not in excluded and i not in random_ids
                ],
                dtype=np.int64,
            )
            count_hard = min(len(eligible), follow["hard_negatives"])
            distinct.append(len(eligible))
            if count_hard:
                chosen = rng.choice(eligible, count_hard, replace=False)
                positions = index(items, chosen)
                if (positions == 0).any():
                    raise ValueError("Retrieval negative outside the catalog vocabulary")
                output[offset + n, random_count : random_count + count_hard] = positions
            negative_ids = items[output[offset + n] - 1]
            if any(i in excluded for i in negative_ids):
                raise ValueError("Negative is an anchor, prior contact or sibling positive")
            hard_draws += count_hard
            fallbacks += follow["hard_negatives"] - count_hard
        summary.append(
            {
                "day": day,
                "pairs": count,
                "hard_draws": hard_draws,
                "random_fallbacks": fallbacks,
                "median_eligible_hard": float(np.median(distinct)),
            }
        )
        offset += count
    if offset != len(output):
        raise ValueError("Training day offsets do not cover the saved sample")
    return output, summary


def audit_predictions(root: Path, variants: list[str], validation: list) -> None:
    checked = 0
    for day, q, _, _, forbidden, _ in validation:
        for variant in variants:
            predictions = pl.read_parquet(root / f"{variant}_{day}_top100.parquet")
            if predictions.select(KEYS).is_duplicated().any():
                raise ValueError("Duplicate recommendation")
            q_index = {r: n for n, r in enumerate(q["request_id"])}
            for r in predictions.iter_rows(named=True):
                if r["item_id"] in forbidden[q_index[r["request_id"]]]:
                    raise ValueError("Anchor or prior-contact item in predictions")
            if predictions.group_by("request_id").len()["len"].max() > 100:
                raise ValueError("Recommendation budget exceeded")
            checked += predictions.height
    write_json(
        root / "audit.json",
        {
            "passed": True,
            "prediction_rows_checked": checked,
            "training_negatives_checked": True,
            "controls_read": False,
        },
    )


def run(config_path: Path = CONFIG_PATH) -> None:
    follow = tomllib.loads(config_path.read_text(encoding="utf-8"))
    frozen = follow.get("freeze_embeddings", False)
    parent, root = Path(follow["parent_dir"]), Path(follow["output_dir"])
    if not (parent / "complete.json").exists():
        raise ValueError("The parent pilot must be complete")
    root.mkdir(exist_ok=True, parents=True)
    if (root / "contract.json").exists():
        raise FileExistsError("Follow-up already started, preserve its registered outputs")
    prior = json.loads((parent / "contract.json").read_text())
    cfg, market = prior["config"], prior["market"]
    if cfg["validation_days"] != [-8, -7] or follow["checkpoints"] != [5, 20]:
        raise ValueError("Unexpected pilot evaluation protocol")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(follow["seed"])
    started = time.perf_counter()
    guard(cfg)
    paths = [
        config_path,
        Path(__file__),
        Path(__file__).with_name("gpu_model.py"),
        Path(__file__).with_name("gpu_pilot.py"),
        parent / "initial.pt",
        parent / "training_arrays.npz",
    ]
    comparison_root = Path(follow["comparison_dir"]) if frozen else None
    if frozen:
        if not (comparison_root / "complete.json").exists():
            raise ValueError("The trainable-embedding comparison must be complete")
        paths.extend(
            [comparison_root / "mixed_negatives.npy", comparison_root / "query_metrics.parquet"]
        )
    write_json(
        root / "contract.json",
        {
            "config": follow,
            "parent_config": cfg,
            "market": market,
            "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "selection": "fixed parent training-selected market",
            "hard_source": (
                "dated original Top300, 8 uniform eligible draws plus 8 parent random draws"
            ),
            "primary_checkpoint": 20,
            "diagnostic_checkpoint": 5,
            "validation_role": "development fold already inspected in parent pilot",
            "controls_read": False,
            "freeze_embeddings": frozen,
        },
    )
    saved = np.load(parent / "training_arrays.npz")
    arrays = {name: saved[name] for name in saved.files}
    if frozen:
        hard = np.load(comparison_root / "mixed_negatives.npy")
        sampling = json.loads((comparison_root / "sampling.json").read_text())
        if hard.shape != arrays["negatives"].shape:
            raise ValueError("Frozen and trainable studies have different negative shapes")
        previous = json.loads((comparison_root / "contract.json").read_text())
        for path in [parent / "initial.pt", parent / "training_arrays.npz"]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != previous["files"][str(path)]:
                raise ValueError("Initial state or training sample changed since the comparison")
        if not json.loads((comparison_root / "audit.json").read_text())["passed"]:
            raise ValueError("Comparison input audit failed")
    else:
        hard, sampling = mixed_negatives(parent, market, cfg, follow, arrays)
    np.save(root / "mixed_negatives.npy", hard)
    write_json(root / "sampling.json", sampling)
    users, items = arrays["user_ids"], arrays["item_ids"]
    state = torch.load(parent / "initial.pt", map_location="cuda", weights_only=True)
    initial_users = state["users.weight"].cpu().numpy()
    initial_items = state["items.weight"].cpu().numpy()
    validation = []
    for day in cfg["validation_days"]:
        q, t, inputs, forbidden = dated_inputs(day, market, users, items, cfg)
        validation.append((day, q, t, inputs, forbidden, selected_base(day, q)))
    x, p, w = [
        torch.as_tensor(arrays[name], device="cuda") for name in ["x", "positive", "weights"]
    ]
    all_metrics, learning = [], []
    variants = []
    for sampling_name, negative_array in [("random", arrays["negatives"]), ("mixed", hard)]:
        negatives = torch.as_tensor(negative_array, device="cuda")
        for weighted in [False, True]:
            name = f"{sampling_name}_{'weighted' if weighted else 'ordinary'}"
            model = Retriever(initial_users.copy(), initial_items.copy()).cuda()
            model.load_state_dict(state)
            if frozen:
                model.freeze_embeddings()
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=1e-4)
            order_rng = np.random.default_rng(cfg["seed"])
            print(
                f"Training {name}, {len(p)} positive pairs, "
                f"trainable_parameters={sum(v.numel() for v in trainable)}",
                flush=True,
            )
            for epoch in range(1, follow["epochs"] + 1):
                order = order_rng.permutation(len(p))
                model.train()
                losses = []
                for start in range(0, len(p), cfg["batch_size"]):
                    guard(cfg)
                    batch = torch.as_tensor(order[start : start + cfg["batch_size"]], device="cuda")
                    query = model.encode(x[batch])
                    positive = (query * model.item_vectors(p[batch])).sum(-1)
                    negative = (query[:, None] * model.item_vectors(negatives[batch])).sum(-1)
                    per_pair = F.softplus((negative - positive[:, None]) / cfg["temperature"]).mean(
                        -1
                    )
                    loss = (per_pair * w[batch]).mean() if weighted else per_pair.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    losses.append(loss.item())
                    time.sleep(0.01)
                learning.append(
                    {
                        "variant": name,
                        "epoch": epoch,
                        "loss": float(np.mean(losses)),
                        "rss_bytes": psutil.Process().memory_info().rss,
                        "free_ram_bytes": psutil.virtual_memory().available,
                    }
                )
                if epoch in follow["checkpoints"]:
                    if frozen and not (
                        torch.equal(model.users.weight, state["users.weight"])
                        and torch.equal(model.items.weight, state["items.weight"])
                    ):
                        raise ValueError("Frozen embeddings changed")
                    tag = f"{name}_e{epoch}"
                    variants.append(tag)
                    result = evaluate(tag, model, validation, items, cfg, root)
                    all_metrics.append(
                        result.with_columns(pl.lit(name).alias("arm"), pl.lit(epoch).alias("epoch"))
                    )
                    torch.save(model.state_dict(), root / f"{tag}.pt")
                    print(
                        f"{tag}: source100={result['source_recall100'].mean():.5f}, "
                        f"fused300={result['recall300'].mean():.5f}",
                        flush=True,
                    )
            del model, optimizer
            torch.cuda.empty_cache()
    metrics = pl.concat(all_metrics)
    metrics.write_parquet(root / "query_metrics.parquet")
    pl.DataFrame(learning).write_csv(root / "training_curve.csv")
    rows = []
    for (variant,), group in metrics.partition_by("variant", as_dict=True).items():
        rows.append(
            {
                "variant": variant,
                "epoch": group["epoch"][0],
                "source_recall100": group["source_recall100"].mean(),
                "base_recall300": group["base_recall300"].mean(),
                "recall300": group["recall300"].mean(),
                "added": int(group["added"].sum()),
                "lost": int(group["lost"].sum()),
                **interval(group, "delta"),
            }
        )
    pl.DataFrame(rows).write_csv(root / "comparison.csv")
    paired = []
    for epoch in follow["checkpoints"]:
        for weights in ["ordinary", "weighted"]:
            a = metrics.filter((pl.col("arm") == f"random_{weights}") & (pl.col("epoch") == epoch))
            b = metrics.filter((pl.col("arm") == f"mixed_{weights}") & (pl.col("epoch") == epoch))
            diff = b.join(
                a.select(
                    "request_id",
                    pl.col("recall300").alias("random_recall"),
                    pl.col("source_recall100").alias("random_source"),
                ),
                on="request_id",
                validate="1:1",
            ).with_columns(
                (pl.col("recall300") - pl.col("random_recall")).alias("sampling_delta"),
                (pl.col("source_recall100") - pl.col("random_source")).alias("source_delta"),
            )
            paired.append(
                {
                    "weights": weights,
                    "epoch": epoch,
                    "fused": interval(diff, "sampling_delta"),
                    "source": interval(diff, "source_delta"),
                }
            )
    write_json(root / "paired_sampling.json", paired)
    if frozen:
        reference = pl.read_parquet(comparison_root / "query_metrics.parquet")
        freezing_effects = []
        for (variant,), group in metrics.partition_by("variant", as_dict=True).items():
            prior_rows = reference.filter(pl.col("variant") == variant)
            if (
                group.select("request_id", "day", "goals")
                .sort("request_id")
                .equals(prior_rows.select("request_id", "day", "goals").sort("request_id"))
                is False
            ):
                raise ValueError("Frozen study changed the validation denominator")
            differences = group.join(
                prior_rows.select(
                    "request_id",
                    pl.col("source_recall100").alias("trainable_source"),
                    pl.col("recall300").alias("trainable_fused"),
                ),
                on="request_id",
                validate="1:1",
            ).with_columns(
                (pl.col("source_recall100") - pl.col("trainable_source")).alias("source_delta"),
                (pl.col("recall300") - pl.col("trainable_fused")).alias("fused_delta"),
            )
            freezing_effects.append(
                {
                    "variant": variant,
                    "source": interval(differences, "source_delta"),
                    "fused": interval(differences, "fused_delta"),
                }
            )
        write_json(root / "paired_freezing.json", freezing_effects)
    else:
        for weights, original in [("ordinary", "ordinary_bpr"), ("weighted", "weighted_bpr")]:
            for day in cfg["validation_days"]:
                old = pl.read_parquet(parent / f"{original}_{day}_top100.parquet").sort(
                    "request_id", "rank"
                )
                new = pl.read_parquet(root / f"random_{weights}_e20_{day}_top100.parquet").sort(
                    "request_id", "rank"
                )
                if not old.equals(new):
                    raise ValueError(
                        "Random-sampling control does not reproduce the parent predictions"
                    )
    audit_predictions(root, variants, validation)
    write_json(
        root / "complete.json",
        {
            "seconds": time.perf_counter() - started,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "parent_controls_reproduced_exactly": not frozen,
            "frozen_embeddings_verified": frozen,
            "trainable_parameters": sum(v.numel() for v in trainable),
            "controls_read": False,
        },
    )
    print(json.dumps(rows, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    run(parser.parse_args().config)
