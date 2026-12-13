"""Build and audit the submission using the frozen quality ranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data-dir", type=Path, default=Path("dataset/public_dataset"))
    result.add_argument("--requests", type=Path)
    result.add_argument(
        "--extra", action="store_true", help="create answer_extra.csv in market batches"
    )
    result.add_argument("--batch-queries", type=int, default=10000)
    result.add_argument("--extra-workers", type=int, choices=[1, 2], default=1)
    result.add_argument("--output-dir", type=Path, default=Path("artifacts/submission-v2"))
    result.add_argument("--output", type=Path, default=Path("answer.csv"))
    result.add_argument(
        "--verify-reference",
        action="store_true",
        help="require the SHA-256 of the fixed public-dataset submission",
    )
    result.add_argument("--dry-run", action="store_true")
    return result


def commands(args: argparse.Namespace) -> list[list[str]]:
    if args.extra:
        if args.requests or args.verify_reference:
            raise ValueError("--extra selects requests_extra.parquet and its own reference")
        if args.output_dir == Path("artifacts/submission-v2"):
            args.output_dir = Path("artifacts/submission-extra-v1")
        if args.output == Path("answer.csv"):
            args.output = Path("answer_extra.csv")
        return [
            [
                "-m",
                "recsys.serving.extra",
                "--data-dir",
                str(args.data_dir),
                "--output-dir",
                str(args.output_dir),
                "--output",
                str(args.output),
                "--batch-queries",
                str(args.batch_queries),
                "--workers",
                str(args.extra_workers),
            ]
        ]
    options = ["--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir)]
    if args.requests:
        options += ["--requests", str(args.requests)]
    return [
        ["-m", "recsys.serving.run", "--stage", stage, *options]
        for stage in ["sources", "features", "export"]
    ]


def publish_answer(source: Path, destination: Path, reference: str | None) -> str:
    checksum = digest(source)
    if reference and checksum != reference:
        raise ValueError(f"Submission differs from the reference: {checksum}")
    if destination.exists():
        if digest(destination) != checksum:
            raise FileExistsError(
                f"Different output already exists: {destination}. Choose --output."
            )
        return checksum
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".csv", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return checksum


def main() -> None:
    args = parser().parse_args()
    planned = commands(args)
    if args.dry_run:
        for command in planned:
            print(subprocess.list2cmdline([sys.executable, *command]))
        print(f"Audited CSV -> {args.output}")
        return
    environment = os.environ.copy()
    for name in [
        "POLARS_MAX_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ]:
        environment.setdefault(name, "2" if name == "POLARS_MAX_THREADS" else "1")
    environment.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    if args.extra:
        subprocess.run(
            [sys.executable, "-X", "utf8", "-u", *planned[0]],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        return
    profile = tomllib.loads((ROOT / "configs/profiles/quality.toml").read_text(encoding="utf-8"))
    release_path = ROOT / profile["release"]
    release = json.loads(release_path.read_text(encoding="utf-8"))
    for name in ["model.txt", "model.json"]:
        if digest(release_path.parent / name) != release["files"][name]:
            raise ValueError(f"Frozen model file changed: {name}")
    directory = ROOT / args.output_dir
    directory.mkdir(exist_ok=True, parents=True)
    started = perf_counter()
    times = {}
    progress = directory / "submission_progress.json"
    try:
        for stage, command in zip(["sources", "features", "export"], commands(args), strict=True):
            progress.write_text(json.dumps({"state": "running", "stage": stage}), encoding="utf-8")
            stage_start = perf_counter()
            subprocess.run(
                [sys.executable, "-X", "utf8", "-u", *command],
                cwd=ROOT,
                env=environment,
                check=True,
            )
            times[stage] = perf_counter() - stage_start
        audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
        source = directory / "answer.csv"
        if audit["violations"] != 0 or digest(source) != audit["answer_sha256"]:
            raise ValueError("Missing or inconsistent successful export audit")
        reference = release["reference_answer"]["sha256"] if args.verify_reference else None
        checksum = publish_answer(source, ROOT / args.output, reference)
        report = {
            "state": "completed",
            "queries": audit["queries"],
            "answer": str((ROOT / args.output).resolve()),
            "answer_sha256": checksum,
            "reference_verified": args.verify_reference,
            "stage_seconds": times,
            "total_seconds": perf_counter() - started,
        }
        (directory / "submission_run.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        progress.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    except Exception as error:
        progress.write_text(json.dumps({"state": "failed", "error": str(error)}), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
