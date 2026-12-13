"""Frozen quality pipeline from public Parquet inputs to an audited answer.csv."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import polars as pl

from recsys.baseline import rank_predictions
from recsys.baselines.common import ClassicConfig
from recsys.benchmarks.retrieval import SOURCES, predict_day
from recsys.expanded.config import write_json
from recsys.expanded.resources import measure
from recsys.integration.data import load_config, memory_source
from recsys.serving.audit import audit, write_answer
from recsys.serving.data import ExportData, FactorCapture
from recsys.serving.model import Profile, fuse_sources, make_features, sha256
from recsys.serving.validation import score_batches, validate


def signature(paths: list[str]) -> dict:
    return {name: sha256(Path(name)) for name in paths}


def ready(path: Path, contract: dict, files: list[Path]) -> bool:
    if not path.exists():
        return False
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous["contract"] != contract:
        raise ValueError(f"Stage contract changed: {path}. Select another output directory.")
    if not all(p.exists() for p in files):
        raise FileNotFoundError(f"Incomplete stage cache: {path}")
    return True


def freeze(args: argparse.Namespace, profile: Profile) -> None:
    files = [args.data_dir / f"{name}.parquet" for name in ["catalog", "history", "requests"]]
    files.append(args.requests)
    contract = {
        "data": {str(p.resolve()): [p.stat().st_size, p.stat().st_mtime_ns] for p in files},
        "model": profile.release.digest("model"),
        "metadata": profile.release.digest("metadata"),
        "candidate_limit": 300,
        "cutoff_us": 0,
        "versions": {
            name: version(name) for name in ["numpy", "polars", "scipy", "implicit", "lightgbm"]
        },
        "classic": asdict(ClassicConfig.load(Path("configs/experiments/classic.toml"))),
        "memory": {
            k: load_config()[k]
            for k in ["memory_days", "memory_items", "memory_half_life_days", "rrf_offset"]
        },
    }
    path = args.output_dir / "contract.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != contract:
        raise ValueError("Export inputs or model changed. Select another output directory.")
    write_json(path, contract)


def sources(args: argparse.Namespace) -> None:
    root = args.output_dir
    contract = signature(
        [
            "src/recsys/serving/run.py",
            "src/recsys/serving/model.py",
            "src/recsys/serving/data.py",
            "src/recsys/baselines/common.py",
            "src/recsys/benchmarks/retrieval.py",
            "src/recsys/benchmarks/data.py",
            "src/recsys/expanded/pools.py",
            "src/recsys/integration/data.py",
            *[str(p) for p in Path("src/recsys/baselines").rglob("model.py")],
        ]
    )
    marker = root / "sources.complete.json"
    required = [
        root / "pool.parquet",
        root / "memory.parquet",
        *[root / "factors" / f"{n}.parquet" for n in ["users", "items", "markets"]],
    ]
    if ready(marker, contract, required):
        print("Source and factor cache verified", flush=True)
        return
    with measure(root, "prepare_context"):
        data = ExportData(args.data_dir, args.requests, root)
    q, _, _ = data.selected(0)
    with measure(root, "memory_retrieval"):
        memory = memory_source(
            data.history(0, q.select("user_id")), q, data.catalog, 0, load_config()
        )
        memory.write_parquet(root / "memory.parquet")
    capture = FactorCapture(root / "factors", data, memory)
    classic = replace(
        ClassicConfig.load(Path(data.config.classic_config)), output_dir=str(data.output)
    )
    with measure(root, "prepare_sources_and_retrieve", queries=q.height):
        predict_day(data, classic, 0, SOURCES, factor_sink=capture)
        capture.finish(classic.als_factors)
    with measure(root, "fuse_top300", queries=q.height):
        frames = {name: pl.read_parquet(data.output / "0" / f"{name}.parquet") for name in SOURCES}
        pool = fuse_sources(frames, memory)
        pool.write_parquet(root / "pool.parquet")
    write_json(marker, {"contract": contract, "queries": q.height, "candidate_rows": pool.height})


def prepare_features(args: argparse.Namespace) -> None:
    root = args.output_dir
    sources(args)
    contract = signature(
        [
            str(root / "sources.complete.json"),
            "src/recsys/serving/model.py",
            "src/recsys/benchmarks/data.py",
            "src/recsys/als_features/factors.py",
            "src/recsys/baseline_data.py",
        ]
    )
    directory = root / "features"
    marker = root / "features.complete.json"
    if marker.exists():
        parts = json.loads(marker.read_text())["parts"]
        if ready(marker, contract, [directory / name for name in parts]):
            print("Feature matrix cache verified", flush=True)
            return
    if not (root / "sources.complete.json").exists():
        raise FileNotFoundError("Prepare candidate sources first")
    data = ExportData(args.data_dir, args.requests, root)
    q, _, _ = data.selected(0)
    events = data.history(0, q.select("user_id"))
    with measure(root, "item_statistics"):
        stats = data.item_stats(0)
    factors = [
        pl.read_parquet(root / "factors" / f"{n}.parquet") for n in ["markets", "users", "items"]
    ]
    directory.mkdir(exist_ok=True)
    parts, rows = [], 0
    for index, queries in enumerate(q.iter_slices(3000)):
        file = directory / f"{index:04d}.parquet"
        # An interrupted stage can reuse completed, contract-matching slices.
        slice_marker = file.with_suffix(".json")
        if ready(slice_marker, contract, [file]):
            rows += pl.scan_parquet(file).select(pl.len()).collect().item()
            parts.append(file.name)
            continue
        pool = (
            pl.scan_parquet(root / "pool.parquet")
            .join(queries.select("request_id").lazy(), on="request_id", how="semi")
            .collect()
        )
        with measure(
            root, "build_features", part=index, queries=queries.height, candidate_rows=pool.height
        ):
            frame = make_features(queries, pool, events, stats, data.catalog, 0, *factors)
            frame.write_parquet(file)
        rows += frame.height
        parts.append(file.name)
        write_json(slice_marker, {"contract": contract})
        print(f"Feature matrix {index}: {frame.height} candidates", flush=True)
    expected = json.loads((root / "sources.complete.json").read_text())["candidate_rows"]
    if rows != expected:
        raise ValueError("Candidate rows lost while preparing feature matrices")
    write_json(marker, {"contract": contract, "parts": parts, "rows": rows})


def export(args: argparse.Namespace, profile: Profile) -> None:
    root = args.output_dir
    prepare_features(args)
    parts = json.loads((root / "features.complete.json").read_text())["parts"]
    scores_dir = root / "scores"
    scores_dir.mkdir(exist_ok=True)
    pieces = []
    for name in parts:
        with measure(root, "load_features", part=name):
            frame = pl.read_parquet(root / "features" / name)
        with measure(root, "encode_and_score", part=name, candidates=frame.height):
            scores = score_batches(profile, frame)
        with measure(root, "rank_and_select", part=name):
            ranked = rank_predictions(frame, scores)
            ranked.write_parquet(scores_dir / name)
            pieces.append(ranked.filter(pl.col("rank") <= 10))
    top = pl.concat(pieces)
    q = pl.read_parquet(root / "context/queries.parquet")
    with measure(root, "audit_and_write", queries=q.height):
        checked = audit(
            q,
            top,
            pl.read_parquet(args.data_dir / "catalog.parquet"),
            pl.read_parquet(root / "context/contacts.parquet"),
        )
        pending = root / "answer.pending.csv"
        write_answer(q, top, pending)
        digest = sha256(pending)
        answer = root / "answer.csv"
        repeated = answer.exists()
        if repeated and sha256(answer) != digest:
            raise ValueError("Repeated export changed recommendations. Pending file retained.")
        pending.replace(answer)
        top.write_parquet(root / "top10.parquet")
    write_json(
        root / "audit.json",
        {**checked, "answer_sha256": digest, "deterministic_replay_verified": repeated},
    )
    print(f"Exported {q.height} requests, audit violations=0, sha256={digest}", flush=True)


def benchmark(args: argparse.Namespace, profile: Profile) -> None:
    root = args.output_dir
    prepare_features(args)
    records = []
    parts = json.loads((root / "features.complete.json").read_text())["parts"]
    total_queries = pl.read_parquet(root / "context/queries.parquet").height
    for repeat in range(2):
        seconds, rows = 0.0, 0
        for name in parts:
            frame = pl.read_parquet(root / "features" / name)
            with measure(root, "warm_scoring", repeat=repeat, part=name) as cost:
                values = score_batches(profile, frame)
                rank_predictions(frame, values).filter(pl.col("rank") <= 10)
            seconds += cost["seconds"]
            rows += frame.height
        records.append(
            {
                "repeat": repeat,
                "queries": total_queries,
                "candidate_rows": rows,
                "seconds": seconds,
                "queries_per_second": total_queries / seconds,
            }
        )
    write_json(
        root / "benchmark.json",
        {
            "scope": "encoding, scoring and Top-10 on loaded feature matrices",
            "threads": 2,
            "runs": records,
            "online_request_latency_measured": False,
            "source_lists_are_request_specific": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/public_dataset"))
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--profile", type=Path, default=Path("configs/profiles/quality.toml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/final-export-v1"))
    parser.add_argument(
        "--stage",
        choices=["all", "validate", "sources", "features", "export", "benchmark"],
        default="all",
    )
    args = parser.parse_args()
    args.requests = args.requests or args.data_dir / "requests.parquet"
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with measure(args.output_dir, "load_profile", stage_name=args.stage):
        profile = Profile(args.profile)
    if args.stage == "validate":
        validate(profile, args.output_dir)
        return
    freeze(args, profile)
    if args.stage == "all":
        for stage in ["sources", "features", "export", "benchmark"]:
            write_json(args.output_dir / "progress.json", {"state": "running", "stage": stage})
            start = perf_counter()
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-u",
                        "-m",
                        "recsys.serving.run",
                        "--stage",
                        stage,
                        "--data-dir",
                        str(args.data_dir),
                        "--requests",
                        str(args.requests),
                        "--profile",
                        str(args.profile),
                        "--output-dir",
                        str(args.output_dir),
                    ],
                    check=True,
                )
            except Exception as error:
                write_json(
                    args.output_dir / "progress.json",
                    {"state": "failed", "stage": stage, "error": str(error)},
                )
                raise
            print(f"Stage {stage} completed in {perf_counter() - start:.1f}s", flush=True)
        write_json(args.output_dir / "progress.json", {"state": "completed"})
    elif args.stage == "sources":
        sources(args)
    elif args.stage == "features":
        prepare_features(args)
    elif args.stage == "export":
        export(args, profile)
    else:
        benchmark(args, profile)


if __name__ == "__main__":
    main()
