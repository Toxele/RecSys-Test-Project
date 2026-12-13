"""Convenient explicit preparation, training and notebook execution commands."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--prepare",
        choices=["none", "baseline", "temporal", "eda", "all"],
        default="none",
        help="all = temporal snapshots + baseline inputs + base EDA caches",
    )
    result.add_argument(
        "--train", choices=["none", "baseline", "rerank", "classic"], default="none"
    )
    result.add_argument(
        "--notebooks", action="store_true", help="execute reports without fitting models"
    )
    result.add_argument(
        "--export", action="store_true", help="run the frozen quality pipeline and audit answer.csv"
    )
    result.add_argument(
        "--only", nargs="+", help="notebook paths relative to notebooks, without .ipynb"
    )
    result.add_argument(
        "--resume", action="store_true", help="resume an interrupted notebook sequence"
    )
    result.add_argument(
        "--dry-run", action="store_true", help="show commands without executing them"
    )
    result.add_argument(
        "--status", action="store_true", help="show the last report execution state"
    )
    result.add_argument("--baseline-config", default="configs/experiments/baseline.toml")
    result.add_argument("--temporal-config", default="configs/experiments/temporal.toml")
    result.add_argument("--rerank-config", default="configs/experiments/reranking.toml")
    result.add_argument("--classic-config", default="configs/experiments/classic.toml")
    result.add_argument("--review-bundle", help="restore complete notebook inputs from a ZIP file")
    result.add_argument("--tracking", action="store_true", help="restore portable MLflow history")
    return result


def plan(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    steps = []
    if args.review_bundle:
        steps.append(
            (
                "Restore notebook inputs",
                ["-m", "recsys.reproducibility.bundle", "restore", "--file", args.review_bundle],
            )
        )
    if args.tracking:
        steps.append(
            ("Restore MLflow history", ["-m", "recsys.reproducibility.tracking", "restore"])
        )
    if args.only and not args.notebooks:
        raise ValueError("--only requires --notebooks")
    if args.prepare in ["temporal", "all"]:
        steps.append(
            (
                "Prepare full temporal queries and targets",
                ["-m", "recsys.temporal", "--config", args.temporal_config],
            )
        )
    if args.prepare in ["baseline", "all"]:
        expression = (
            "from pathlib import Path; "
            "from recsys.baseline_data import BaselineConfig,prepare_all; "
            f"prepare_all(BaselineConfig.load(Path({args.baseline_config!r})))"
        )
        steps.append(("Prepare or verify baseline input cache", ["-c", expression]))
    if args.prepare in ["eda", "all"]:
        steps.append(
            (
                "Warm base EDA caches and update these reports",
                [
                    "-m",
                    "recsys.notebook_workflow",
                    "--notebooks",
                    "01_data_and_validation",
                    "time/01_activity_trend",
                    "users/01_activity_and_repeats",
                    "intent/01_repeats_and_contact",
                ],
            )
        )
    if args.train == "baseline":
        steps.append(
            (
                "Train feature ablations",
                [
                    "-m",
                    "recsys.baseline",
                    "--config",
                    args.baseline_config,
                    "--variants",
                    "base",
                    "eda",
                    "intent",
                    "no_week",
                ],
            )
        )
    elif args.train == "rerank":
        steps.append(
            ("Train six rerankers", ["-m", "recsys.reranking.run", "--config", args.rerank_config])
        )
    elif args.train == "classic":
        steps.append(
            (
                "Run four classical sources including CPU ALS and co-visitation",
                ["-m", "recsys.baselines.run", "--config", args.classic_config],
            )
        )
    if args.export:
        steps.append(
            ("Export and audit recommendations", ["scripts/make_answer.py", "--verify-reference"])
        )
    if args.notebooks:
        command = ["-m", "recsys.notebook_workflow"]
        if args.only:
            command.extend(["--notebooks", *args.only])
        if args.resume:
            command.append("--resume")
        steps.append(("Execute selected reports", command))
    return steps


def main() -> None:
    arguments = parser()
    args = arguments.parse_args()
    if args.status:
        state = ROOT / "artifacts/notebook-refresh-v1/execution_progress.json"
        print(state.read_text(encoding="utf-8") if state.exists() else "No report run recorded")
    try:
        steps = plan(args)
    except ValueError as error:
        arguments.error(str(error))
    if not steps and not args.status:
        arguments.print_help()
    environment = os.environ.copy()
    for name in [
        "POLARS_MAX_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ]:
        environment.setdefault(name, "2" if name == "POLARS_MAX_THREADS" else "1")
    for title, command in steps:
        print(f"\n{title}", flush=True)
        if args.dry_run:
            print(subprocess.list2cmdline([sys.executable, *command]))
        else:
            subprocess.run(
                [sys.executable, "-X", "utf8", "-u", *command],
                cwd=ROOT,
                env=environment,
                check=True,
            )


if __name__ == "__main__":
    main()
