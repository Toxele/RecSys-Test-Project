"""Bounded-memory export of the extended request set with resumable market batches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import polars as pl

from recsys.expanded.config import write_json
from recsys.releases import Release, sha256
from recsys.serving.audit import audit, write_answer


def market_batches(queries: pl.DataFrame, limit: int) -> list[pl.DataFrame]:
    if limit < 1:
        raise ValueError("Batch size must be positive")
    groups = queries.partition_by(["microcat_id", "region_id"], maintain_order=True)
    batches, current, size = [], [], 0
    for group in groups:
        if current and size + group.height > limit:
            batches.append(pl.concat(current))
            current, size = [], 0
        current.append(group)
        size += group.height
    if current:
        batches.append(pl.concat(current))
    return batches


def shared_requests(primary: pl.DataFrame, extra: pl.DataFrame) -> None:
    keys = ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]
    matched = primary.select(keys).join(extra.select(keys), on=keys, how="semi")
    if matched.height != primary.height:
        raise ValueError("Extended requests do not contain the original request records")


def combine_answers(
    queries: pl.DataFrame, pieces: list[pl.DataFrame], primary: pl.DataFrame
) -> tuple[pl.DataFrame, int]:
    combined = pl.concat(pieces)
    if combined["request_id"].n_unique() != combined.height:
        raise ValueError("Duplicate extended output request")
    if combined.join(queries.select("request_id"), on="request_id", how="anti").height:
        raise ValueError("Unexpected extended output request")
    if combined.height != queries.height:
        raise ValueError("Incomplete extended output")
    checked = combined.join(primary, on="request_id", how="inner", suffix="_primary")
    changed = checked.filter(pl.col("item_ids") != pl.col("item_ids_primary")).height
    if checked.height != primary.height:
        raise ValueError("Missing primary output request")
    combined = combined.join(primary, on="request_id", how="left", suffix="_primary").select(
        "request_id", pl.coalesce("item_ids_primary", "item_ids").alias("item_ids")
    )
    return queries.select("request_id").join(
        combined, on="request_id", how="left", maintain_order="left", validate="1:1"
    ), changed


def ranked_lists(answer: pl.DataFrame) -> pl.DataFrame:
    return (
        answer.with_columns(pl.col("item_ids").str.split(" "))
        .explode("item_ids", empty_as_null=True)
        .filter(pl.col("item_ids").is_not_null() & (pl.col("item_ids") != ""))
        .rename({"item_ids": "item_id"})
        .with_columns(
            pl.col("item_id").cast(pl.Int64),
            pl.col("item_id").cum_count().over("request_id").alias("rank"),
        )
    )


def remove_work(root: Path, work: Path) -> None:
    intended = (root / "work").resolve()
    target = work.resolve()
    if not target.is_relative_to(intended) or target == intended:
        raise ValueError("Scratch directory escapes the extended export")
    if target.exists():
        shutil.rmtree(target)


def run_batch(
    index: int, batch: pl.DataFrame, root: Path, raw: Path, columns: list[str], batch_count: int
) -> int:
    stats = root / "shared/item_stats.parquet"
    stats_marker = root / "shared/item_stats.json"
    name = f"{index:04d}"
    part = root / "parts" / f"{name}.csv"
    audit_path = root / "audits" / f"{name}.json"
    work = root / "work" / name
    if part.exists() and audit_path.exists():
        info = json.loads(audit_path.read_text(encoding="utf-8"))
        if sha256(part) != info["answer_sha256"] or info["queries"] != batch.height:
            raise ValueError(f"Invalid completed batch: {name}")
        remove_work(root, work)
        return batch.height
    request_file = root / "requests" / f"{name}.parquet"
    if not request_file.exists():
        batch.select(columns).write_parquet(request_file)
    local_stats = work / "sources/item_stats/0.parquet"
    if stats.exists() and not local_stats.exists():
        local_stats.parent.mkdir(exist_ok=True, parents=True)
        try:
            os.link(stats, local_stats)
        except OSError:
            shutil.copyfile(stats, local_stats)
    print(f"Extra batch {index + 1}/{batch_count}: {batch.height} requests", flush=True)
    for stage in ["sources", "features", "export"]:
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
                str(raw),
                "--requests",
                str(request_file),
                "--output-dir",
                str(work),
            ],
            check=True,
        )
    info = json.loads((work / "audit.json").read_text(encoding="utf-8"))
    if info["violations"] or info["queries"] != batch.height:
        raise ValueError(f"Invalid extended batch audit: {name}")
    shutil.copyfile(work / "answer.csv", part)
    if sha256(part) != info["answer_sha256"]:
        raise ValueError("Batch copy checksum differs")
    if not stats.exists():
        os.link(local_stats, stats)
        write_json(stats_marker, {"sha256": sha256(stats)})
    write_json(audit_path, info)
    remove_work(root, work)
    return batch.height


def run(args: argparse.Namespace) -> None:
    started = perf_counter()
    root = args.output_dir.resolve()
    root.mkdir(exist_ok=True, parents=True)
    release = Release(Path("models/quality/release.json"))
    release.verify()
    raw = args.data_dir.resolve()
    fingerprints = {p.name: sha256(p) for p in sorted(raw.glob("*.parquet"))}
    expected_data = release.manifest["reference_answer"]["data_sha256"]
    if any(fingerprints.get(name) != digest for name, digest in expected_data.items()):
        raise ValueError("Extended export expects the frozen public dataset")
    primary_queries = pl.read_parquet(raw / "requests.parquet")
    original = pl.read_parquet(raw / "requests_extra.parquet")
    if original["request_id"].n_unique() != original.height:
        raise ValueError("Duplicate extended request IDs")
    shared_requests(primary_queries, original)
    main = Path("answer.csv")
    if not main.exists():
        subprocess.run([sys.executable, "scripts/make_answer.py", "--verify-reference"], check=True)
    if sha256(main) != release.manifest["reference_answer"]["sha256"]:
        raise ValueError("Primary answer differs from the frozen submission")
    primary_answer = pl.read_csv(main, infer_schema_length=0)
    if primary_answer["request_id"].to_list() != primary_queries["request_id"].to_list():
        raise ValueError("Primary answer request order differs")
    catalog = pl.read_parquet(raw / "catalog.parquet")
    queries = original.join(
        catalog.rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"}),
        on="anchor_item_id",
        how="left",
        maintain_order="left",
        validate="m:1",
    )
    if queries["microcat_id"].null_count() or queries["region_id"].null_count():
        raise ValueError("Extended anchor is absent from catalog")
    batches = market_batches(queries, args.batch_queries)
    contract = {
        "data_sha256": fingerprints,
        "model": release.digest("model"),
        "metadata": release.digest("metadata"),
        "primary_answer": sha256(main),
        "batch_queries": args.batch_queries,
        "implementation": sha256(Path(__file__)),
        "source_files": {str(p): sha256(p) for p in sorted(Path("src/recsys").rglob("*.py"))},
        "batches": [
            {
                "queries": q.height,
                "request_ids_sha256": hashlib.sha256(
                    json.dumps(q["request_id"].to_list()).encode()
                ).hexdigest(),
            }
            for q in batches
        ],
        "configs": {
            name: sha256(Path(name))
            for name in [
                "configs/experiments/classic.toml",
                "configs/experiments/research.toml",
                "configs/experiments/baseline.toml",
                "configs/experiments/integration.toml",
                "configs/profiles/quality.toml",
                "uv.lock",
            ]
        },
    }
    marker = root / "contract.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != contract:
        raise ValueError("Extended export contract changed. Select another output directory.")
    write_json(marker, contract)
    for directory in ["parts", "requests", "audits", "shared"]:
        (root / directory).mkdir(exist_ok=True)
    stats = root / "shared/item_stats.parquet"
    stats_marker = root / "shared/item_stats.json"
    if stats.exists() and (
        not stats_marker.exists()
        or json.loads(stats_marker.read_text(encoding="utf-8"))["sha256"] != sha256(stats)
    ):
        raise ValueError("Shared statistics checksum differs")
    completed, completed_batches = 0, 0

    def progress() -> None:
        write_json(
            root / "progress.json",
            {
                "state": "running",
                "completed_batches": completed_batches,
                "batches": len(batches),
                "completed_requests": completed,
                "queries": original.height,
                "workers": args.workers,
            },
        )
        print(
            f"Extra completed {completed}/{original.height}, {perf_counter() - started:.1f}s",
            flush=True,
        )

    progress()
    # The first batch builds shared statistics before concurrent readers start.
    completed += run_batch(0, batches[0], root, raw, original.columns, len(batches))
    completed_batches += 1
    progress()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = [
            executor.submit(run_batch, i, batch, root, raw, original.columns, len(batches))
            for i, batch in enumerate(batches[1:], 1)
        ]
        for future in as_completed(pending):
            completed += future.result()
            completed_batches += 1
            progress()
    answer, replaced = combine_answers(
        original,
        [
            pl.read_csv(root / "parts" / f"{i:04d}.csv", infer_schema_length=0)
            for i in range(len(batches))
        ],
        primary_answer,
    )
    contacts = (
        pl.scan_parquet(raw / "history.parquet")
        .filter(
            (pl.col("event_time_offset_us") <= 0) & (pl.col("event_type") == "first_text_message")
        )
        .join(original.select("user_id").unique().lazy(), on="user_id", how="semi")
        .select("user_id", "item_id")
        .unique()
        .collect(engine="streaming")
    )
    top = ranked_lists(answer)
    checked = audit(queries, top, catalog, contacts)
    output = args.output.resolve()
    write_answer(original, top, root / "answer.csv")
    digest = sha256(root / "answer.csv")
    expected = release.manifest.get("reference_extra", {}).get("sha256")
    if expected and digest != expected:
        raise ValueError("Extended answer differs from the frozen reference")
    if output.exists() and sha256(output) != digest:
        raise FileExistsError(f"Different extended output already exists: {output}")
    output.parent.mkdir(exist_ok=True, parents=True)
    if output != root / "answer.csv" and not output.exists():
        pending = output.with_name(output.name + ".pending")
        shutil.copyfile(root / "answer.csv", pending)
        pending.replace(output)
    result = {
        **checked,
        "state": "completed",
        "answer_sha256": digest,
        "batches": len(batches),
        "batch_queries": args.batch_queries,
        "reused_primary_requests": primary_answer.height,
        "primary_order_differences_before_reuse": replaced,
        "total_seconds": perf_counter() - started,
    }
    write_json(root / "audit.json", result)
    write_json(root / "progress.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/submission-extra-v1"))
    parser.add_argument("--output", type=Path, default=Path("answer_extra.csv"))
    parser.add_argument("--batch-queries", type=int, default=10000)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        args.output_dir.mkdir(exist_ok=True, parents=True)
        write_json(args.output_dir / "progress.json", {"state": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
