from __future__ import annotations

import argparse
import json
from pathlib import Path

from recsys.expanded.config import ExpandedConfig, freeze
from recsys.expanded.resources import measure

TRAINING_MODULES = [
    "__init__",
    "resources",
    "data",
    "pools",
    "audit",
    "models",
    "cascade",
    "worker",
    "run",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/expanded.toml"))
    parser.add_argument(
        "--action",
        choices=["prepare", "model", "cascade", "diagnostics", "probe", "report"],
        required=True,
    )
    parser.add_argument("--family", default="light")
    parser.add_argument("--day", type=int)
    parser.add_argument("--name")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    config = ExpandedConfig.load(args.config)
    freeze(config, "training", TRAINING_MODULES)
    with measure(
        Path(config.output_dir),
        "worker_total",
        action=args.action,
        family=args.family,
        day=args.day,
        model=args.name,
        split=args.split,
    ):
        if args.action == "report":
            from recsys.expanded.report import run

            run(config)
            return
        if args.action == "probe":
            from recsys.expanded.probe import run

            run(config)
            return
        from recsys.expanded.data import ExpandedData

        data = ExpandedData(config)
        if args.action == "prepare":
            from recsys.expanded.pools import prepare_features

            if args.day is None:
                raise ValueError("Preparation requires a cutoff")
            prepare_features(data, args.day, args.family)
        elif args.action == "cascade":
            from recsys.expanded.cascade import prepare

            prepare(data, args.family, args.split)
        elif args.action == "diagnostics":
            from recsys.expanded.diagnostics import run

            run(data)
        else:
            from recsys.expanded.models import ModelSpec, evaluate

            plan = json.loads((data.output / "plan.json").read_text(encoding="utf-8"))
            specification = next(row for row in plan["models"] if row["name"] == args.name)
            evaluate(data, ModelSpec(**specification), args.split)


if __name__ == "__main__":
    main()
