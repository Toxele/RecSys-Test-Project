from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from recsys.baseline_data import DAY_US, BaselineConfig, dataset_manifest
from recsys.baselines.common import ClassicConfig
from recsys.baselines.implicit_als.model import fit_market
from recsys.expanded.config import write_json
from recsys.expanded.resources import measure

KEYS = ["request_id", "item_id"]
FEATURES = [
    "full_als_user_dot",
    "full_als_anchor_cosine",
    "full_als_user_dot_known",
    "full_als_anchor_cosine_known",
]


def config() -> dict:
    return tomllib.loads(Path("configs/experiments/full_als.toml").read_text(encoding="utf-8"))


def matrix_path(day: int, queries: pl.DataFrame) -> tuple[Path, pl.DataFrame, ClassicConfig, dict]:
    classic = replace(
        ClassicConfig.load(Path("configs/experiments/classic.toml")),
        output_dir="artifacts/expanded-v1",
    )
    protocol = BaselineConfig.load(Path("configs/experiments/baseline.toml"))
    dataset = dataset_manifest(protocol)
    markets = (
        queries.select("microcat_id", "region_id")
        .unique()
        .sort("microcat_id", "region_id")
        .with_row_index("market_id")
    )
    payload = {
        "dataset": dataset,
        "days": classic.fit_days,
        "favorite": classic.favorite_weight,
        "message": classic.message_weight,
        "markets": markets.sort("market_id").to_dicts(),
        "implementation": hashlib.sha256(
            Path("src/recsys/baselines/common.py").read_bytes()
        ).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(classic.output_dir).parent / "classic-cache" / key / f"{day}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dated interaction cache: {path}. No raw-history rebuild was started."
        )
    return path, markets, classic, dataset


def subset(
    ids: np.ndarray, vectors: np.ndarray, requested: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    chosen = np.unique(requested)
    positions = np.searchsorted(ids, chosen)
    valid = positions < len(ids)
    valid[valid] &= ids[positions[valid]] == chosen[valid]
    return chosen[valid], vectors[positions[valid]].copy()


def frame(market: int, ids: np.ndarray, values: np.ndarray, kind: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "market_id": np.full(len(ids), market, dtype=np.uint32),
            f"{kind}_id": ids,
            "factor": pl.Series("factor", values, dtype=pl.Array(pl.Float32, values.shape[1])),
        }
    )


def prepare(cfg: dict, day: int) -> None:
    directory = Path(cfg["output_dir"]) / str(day)
    marker = directory / "factors.complete.json"
    directory.mkdir(parents=True, exist_ok=True)
    queries = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
    path, markets, classic, dataset = matrix_path(day, queries)
    if marker.exists():
        validate_cache(json.loads(marker.read_text(encoding="utf-8")), day, classic, path)
        for name in ["users", "items", "markets"]:
            if not (directory / f"{name}.parquet").exists():
                raise FileNotFoundError(f"Incomplete factor cache: {directory / name}")
        return
    queries = queries.join(markets, on=["microcat_id", "region_id"])
    pool = (
        pl.scan_parquet(Path(cfg["integration_dir"]) / str(day) / "pool_als_1.parquet")
        .filter(pl.col("rank") <= cfg["candidate_limit"])
        .select(KEYS)
        .collect()
    )
    wanted = (
        pool.join(queries.select("request_id", "market_id"), on="request_id")
        .group_by("market_id")
        .agg(pl.col("item_id").unique().alias("items"))
    )
    item_map = {
        r["market_id"]: np.asarray(r["items"], dtype=np.int64) for r in wanted.iter_rows(named=True)
    }
    source_path = Path("artifacts/expanded-v1") / str(day) / "implicit_als.parquet"
    if not source_path.with_suffix(".complete.json").exists():
        source_path = Path("artifacts/research-v1") / str(day) / "implicit_als.parquet"
    source = (
        pl.read_parquet(source_path)
        .filter(pl.col("source") == "model")
        .join(pool, on=KEYS)
        .join(queries.select("request_id", "user_id", "market_id"), on="request_id")
    )
    source_groups = source.partition_by("market_id", as_dict=True)
    with measure(Path(cfg["output_dir"]), "restore_dated_factors", day=day) as cost:
        matrix = pl.read_parquet(path)
        if (
            matrix["last_us"].max() > day * DAY_US
            or matrix["last_us"].min() <= (day - classic.fit_days) * DAY_US
        ):
            raise ValueError("Wrong interaction cutoff/window")
        max_input = int(matrix["last_us"].max())
        parts = matrix.partition_by("market_id", as_dict=True)
        empty = matrix.clear()
        del matrix
        user_parts, item_parts, checks = [], [], []
        started = perf_counter()
        groups = queries.partition_by("market_id", as_dict=True)
        for i, (key, q) in enumerate(groups.items(), 1):
            market = int(key[0])
            interactions = parts.pop(key, empty)
            if not interactions.height:
                continue
            users, items, model = fit_market(interactions, day, classic)
            needed_items = np.r_[
                item_map.get(market, np.array([], dtype=np.int64)), q["anchor_item_id"].to_numpy()
            ]
            uids, uf = subset(users, model.user_factors, q["user_id"].to_numpy())
            iids, factors = subset(items, model.item_factors, needed_items)
            user_parts.append(frame(market, uids, uf, "user"))
            item_parts.append(frame(market, iids, factors, "item"))
            check = source_groups.get(key)
            if check is not None and check.height:
                check = check.sort("request_id", "rank", "item_id").head(1000)
                ui = np.searchsorted(users, check["user_id"].to_numpy())
                ii = np.searchsorted(items, check["item_id"].to_numpy())
                scores = np.einsum("ij,ij->i", model.user_factors[ui], model.item_factors[ii])
                actual = check["score"].to_numpy()
                if not np.allclose(
                    scores, actual, atol=cfg["score_check_atol"], rtol=cfg["score_check_rtol"]
                ):
                    raise ValueError(
                        f"Recovered ALS differs from frozen source in market={market}, day={day}"
                    )
                checks.append(
                    {
                        "market_id": market,
                        "pairs": len(scores),
                        "max_abs_error": float(np.max(np.abs(scores - actual))),
                    }
                )
            del model, interactions
            if i % 100 == 0:
                print(
                    f"Factors day={day}: {i}/{len(groups)} markets, "
                    f"{perf_counter() - started:.1f}s",
                    flush=True,
                )
        if not user_parts or not item_parts:
            raise ValueError("No recoverable factor vectors")
        user_frame = pl.concat(user_parts, how="vertical_relaxed")
        item_frame = pl.concat(item_parts, how="vertical_relaxed")
        for name, result in [("users", user_frame), ("items", item_frame), ("markets", markets)]:
            temporary = directory / f"{name}.tmp.parquet"
            result.write_parquet(temporary)
            temporary.replace(directory / f"{name}.parquet")
        pl.DataFrame(checks).write_csv(directory / "native_score_checks.csv")
    write_json(
        marker,
        {
            "day": day,
            "max_input_us": max_input,
            "als_parameters": asdict(classic),
            "matrix_path": str(path),
            "matrix_bytes": path.stat().st_size,
            "matrix_mtime_ns": path.stat().st_mtime_ns,
            "dataset": dataset,
            "user_vectors": user_frame.height,
            "item_vectors": item_frame.height,
            "dimensions": classic.als_factors,
            "cost": cost,
            "native_score_pairs_verified": sum(r["pairs"] for r in checks),
            "max_native_score_error": max((r["max_abs_error"] for r in checks), default=0),
            "scope": (
                "fitted on full dated market matrices, "
                "saved only vectors required by fixed queries/candidates"
            ),
        },
    )
    print(f"Completed factors day={day}, seconds={cost['seconds']:.1f}", flush=True)


def validate_cache(info: dict, day: int, classic: ClassicConfig, matrix: Path) -> None:
    """Reject stale snapshots instead of silently reusing a completion marker."""
    expected = {
        "day": day,
        "als_parameters": asdict(classic),
        "matrix_path": str(matrix),
        "matrix_bytes": matrix.stat().st_size,
        "matrix_mtime_ns": matrix.stat().st_mtime_ns,
        "dimensions": classic.als_factors,
    }
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"Stale factor cache: {key} differs; use a new output directory")
    if info["max_input_us"] > day * DAY_US:
        raise ValueError("Future factors in cache")


def similarities(
    queries: pl.DataFrame,
    pool: pl.DataFrame,
    markets: pl.DataFrame,
    users: pl.DataFrame,
    items: pl.DataFrame,
    batch_rows: int,
) -> pl.DataFrame:
    users = users.with_row_index("uindex")
    items = items.with_row_index("iindex")
    q = queries.select("request_id", "user_id", "anchor_item_id", "microcat_id", "region_id").join(
        markets, on=["microcat_id", "region_id"]
    )
    joined = (
        pool.select(KEYS)
        .join(q, on="request_id")
        .join(
            users.select("market_id", "user_id", "uindex"), on=["market_id", "user_id"], how="left"
        )
        .join(
            items.select("market_id", "item_id", "iindex"), on=["market_id", "item_id"], how="left"
        )
        .join(
            items.select(
                "market_id",
                pl.col("item_id").alias("anchor_item_id"),
                pl.col("iindex").alias("aindex"),
            ),
            on=["market_id", "anchor_item_id"],
            how="left",
        )
    )
    if joined.height != pool.height or joined.select(KEYS).is_duplicated().any():
        raise ValueError("Factor joins changed candidates")
    uv, iv = users["factor"].to_numpy(), items["factor"].to_numpy()
    uv = np.vstack([uv, np.zeros((1, uv.shape[1]), dtype=np.float32)])
    iv = np.vstack([iv, np.zeros((1, iv.shape[1]), dtype=np.float32)])
    ui = joined["uindex"].fill_null(users.height).to_numpy().astype(np.intp)
    ci = joined["iindex"].fill_null(items.height).to_numpy().astype(np.intp)
    ai = joined["aindex"].fill_null(items.height).to_numpy().astype(np.intp)
    norms = np.linalg.norm(iv, axis=1)
    dot, cosine = (
        np.zeros(joined.height, dtype=np.float32),
        np.zeros(joined.height, dtype=np.float32),
    )
    known_dot = (ui < users.height) & (ci < items.height)
    known_cos = (
        (ai < items.height) & (ci < items.height) & (norms[ai] > 1e-12) & (norms[ci] > 1e-12)
    )
    for start in range(0, joined.height, batch_rows):
        end = min(start + batch_rows, joined.height)
        dot[start:end] = np.einsum("ij,ij->i", uv[ui[start:end]], iv[ci[start:end]])
        numerator = np.einsum("ij,ij->i", iv[ai[start:end]], iv[ci[start:end]])
        denominator = norms[ai[start:end]] * norms[ci[start:end]]
        cosine[start:end] = np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12
        )
    return joined.select(KEYS).with_columns(
        pl.Series(FEATURES[0], dot),
        pl.Series(FEATURES[1], np.clip(cosine, -1, 1)),
        pl.Series(FEATURES[2], known_dot.astype(np.int8)),
        pl.Series(FEATURES[3], known_cos.astype(np.int8)),
    )


def prepare_features(cfg: dict, day: int) -> None:
    directory = Path(cfg["output_dir"]) / str(day)
    marker = directory / "features.complete.json"
    if marker.exists():
        if cfg["candidate_limit"] != 300:
            raise ValueError("Cached features belong to the registered Top-300 experiment")
        if not (directory / "features.parquet").exists():
            raise FileNotFoundError(f"Incomplete feature cache: {directory}")
        return
    info = json.loads((directory / "factors.complete.json").read_text(encoding="utf-8"))
    if info["max_input_us"] > day * DAY_US:
        raise ValueError("Future factors")
    q = pl.read_parquet(Path("artifacts/research-v1") / str(day) / "scored_queries.parquet")
    pool = pl.read_parquet(Path(cfg["integration_dir"]) / str(day) / "pool_als_1.parquet").filter(
        pl.col("rank") <= cfg["candidate_limit"]
    )
    with measure(Path(cfg["output_dir"]), "full_similarity_features", day=day) as cost:
        result = similarities(
            q,
            pool,
            pl.read_parquet(directory / "markets.parquet"),
            pl.read_parquet(directory / "users.parquet"),
            pl.read_parquet(directory / "items.parquet"),
            cfg["batch_rows"],
        )
        result.write_parquet(directory / "features.parquet")
    write_json(
        marker,
        {
            "rows": result.height,
            "dot_coverage": result[FEATURES[2]].mean(),
            "cosine_coverage": result[FEATURES[3]].mean(),
            "cost": cost,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", type=int, required=True)
    args = parser.parse_args()
    cfg = config()
    prepare(cfg, args.day)
    prepare_features(cfg, args.day)


if __name__ == "__main__":
    main()
