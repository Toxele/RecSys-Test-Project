"""Portable inputs for notebook review, independent of model retraining."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

DIAGNOSTIC_FILES = [
    "cold_targets.parquet",
    "cold_summary.json",
    "cold_by_day.csv",
    "cold_by_microcat_id.csv",
    "cold_by_region_id.csv",
    "sample_provenance.json",
    "ranking_stages.csv",
    "target_errors.parquet",
    "paired_feature_comparison.csv",
    "model_comparison.csv",
    "experiment_user_slices.csv",
    "experiment_target_slices.csv",
]
ALS_FILES = [
    "rank_conditioned_comparison.csv",
    "rank_conditioned_counts.csv",
    "matching.complete.json",
    "factor_coverage.csv",
    "model/result.json",
    "target_slices.csv",
    "model/daily.csv",
    "paired_factor_separation.csv",
    "paired_factor_complementarity.csv",
    "feature_ablation.csv",
]
REPRESENTATION_FILES = [
    "user_anchor_comparison.csv",
    "user_anchor_agreement.csv",
    "als_target_sources.parquet",
    "als_extra_sources.csv",
    "coverage_intervals.json",
    "complete.json",
]


def required(
    include_als: bool, include_representations: bool = False, include_multiday: bool = False
) -> list[str]:
    paths = [f"artifacts/error-analysis-v1/{name}" for name in DIAGNOSTIC_FILES]
    paths += [
        "notebooks/validation/03_cold_target_audit.ipynb",
        "notebooks/experiments/06_ranking_errors_and_features.ipynb",
    ]
    if include_als:
        paths += [f"artifacts/full-als-v1/{name}" for name in ALS_FILES]
        paths += ["notebooks/experiments/07_full_als_and_matched_ranks.ipynb"]
    if include_representations:
        paths += [f"artifacts/representation-eda-v1/{name}" for name in REPRESENTATION_FILES]
        paths += [
            f"artifacts/sparse-coverage-v1/{name}"
            for name in [
                "targets.parquet",
                "complete.json",
                "within_market_audience.csv",
                "native_recall_depth.csv",
            ]
        ]
        paths += [
            f"notebooks/representations/{name}.ipynb"
            for name in ["01_user_vs_anchor", "02_als_missed_targets"]
        ]
        paths += ["notebooks/representations/03_sparse_item_coverage.ipynb"]
    if include_multiday:
        paths += [
            f"artifacts/multiday-v1/{name}"
            for name in ["summary.csv", "daily_summary.csv", "costs.csv", "retrieval_gate.json"]
        ]
        paths += ["notebooks/retrieval/01_multiday_covisitation.ipynb"]
    return paths


def check(
    root: Path,
    include_als: bool,
    include_representations: bool = False,
    include_multiday: bool = False,
) -> None:
    missing = [
        p
        for p in required(include_als, include_representations, include_multiday)
        if not (root / p).is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing notebook inputs:\n" + "\n".join(missing))


def pack(
    root: Path,
    destination: Path,
    include_als: bool,
    include_representations: bool = False,
    include_multiday: bool = False,
) -> None:
    check(root, include_als, include_representations, include_multiday)
    manifest = {
        "format": 1,
        "scope": "notebook report inputs, not model retraining",
        "files": {
            p: hashlib.sha256((root / p).read_bytes()).hexdigest()
            for p in required(include_als, include_representations, include_multiday)
        },
    }
    destination.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for path in manifest["files"]:
            archive.write(root / path, path)


def unpack(root: Path, source: Path) -> None:
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive members")
        manifest = json.loads(archive.read("manifest.json"))
        files = manifest["files"]
        allowed = set(required(True, True, True))
        if manifest["format"] != 1 or not set(files).issubset(allowed):
            raise ValueError("Unsupported bundle contents")
        if set(names) != {"manifest.json", *files}:
            raise ValueError("Unexpected archive members")
        # Validate all members before writing any file.
        content = {}
        for name, digest in files.items():
            path = PurePosixPath(name)
            target = (root / name).resolve()
            if (
                path.is_absolute()
                or ".." in path.parts
                or not target.is_relative_to(root.resolve())
            ):
                raise ValueError("Bundle path escapes workspace")
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Existing input differs: {name}")
            content[target] = data
        for target, data in content.items():
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "pack", "unpack"])
    parser.add_argument("--file", type=Path, default=Path("artifacts/review-inputs.zip"))
    parser.add_argument("--include-als", action="store_true")
    parser.add_argument("--include-representations", action="store_true")
    parser.add_argument("--include-multiday", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    if not (root / "pyproject.toml").exists():
        raise ValueError("Run from the project root")
    if args.action == "check":
        check(root, args.include_als, args.include_representations, args.include_multiday)
    elif args.action == "pack":
        pack(root, args.file, args.include_als, args.include_representations, args.include_multiday)
    else:
        unpack(root, args.file)
    print(f"Completed {args.action}: notebook report inputs")


if __name__ == "__main__":
    main()
