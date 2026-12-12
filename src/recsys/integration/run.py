from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import polars as pl
import psutil
from mlflow import MlflowClient

from recsys.expanded.config import write_json
from recsys.integration.data import Data, freeze, load_config
from recsys.integration.models import compare, evaluate


def initial_plan(cfg: dict) -> list[dict]:
    items = [
        ("A_light100", "light", False, 100),
        ("B_memory100", "light", True, 100),
        ("C_light300", "light", False, 300),
        ("D_memory300", "light", True, 300),
        ("E_als300", "als", False, 300),
        ("F_full300", "als", True, 300),
    ]
    return [
        {
            "name": name,
            "family": family,
            "memory": memory,
            "limit": limit,
            "days": cfg["train_days"],
        }
        for name, family, memory, limit in items
    ]


def invoke(action: str, *args: str) -> None:
    print(f"Stage: {action} {' '.join(args)}", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "recsys.integration.run",
            "--action",
            action,
            *args,
        ],
        check=True,
    )


def summarize(root: Path) -> pl.DataFrame:
    rows = [
        json.loads(p.read_text(encoding="utf-8")) for p in (root / "models").glob("*/result.json")
    ]
    result = pl.DataFrame(rows).sort("ndcg_10_positive", descending=True)
    result.write_csv(root / "comparison.csv")
    return result


def run(cfg: dict) -> None:
    freeze(cfg)
    root = Path(cfg["output_dir"])
    plan = initial_plan(cfg)
    write_json(
        root / "plan.json",
        {
            "models": plan,
            "source_gate_500": (
                "F versus C delta >= threshold and paired interval lower >0; expand top two"
            ),
            "cascade_gate": "optimistic feature saving >= configured full batch fraction",
            "selection_split": "validation only; old control results previously inspected",
            "target_protocol": "unchanged temporal-full-v2",
            "hyperparameter_search": False,
        },
    )
    for family in ["light", "als"]:
        for day in cfg["train_days"] + cfg["validation_days"]:
            if family == "als":
                # The dedicated source producer runs independently; never duplicate its fit.
                source = Path("artifacts/expanded-v1") / str(day) / "implicit_als.complete.json"
                legacy = Path("artifacts/research-v1") / str(day) / "implicit_als.complete.json"
                feature_marker = source.with_name("features_als.complete.json")
                missing_producer = 0
                while not legacy.exists() and not feature_marker.exists():
                    print(f"Waiting for completed ALS source day={day}", flush=True)
                    active = any(
                        "recsys.expanded.worker" in " ".join(p.info["cmdline"] or [])
                        for p in psutil.process_iter(["cmdline"])
                    )
                    missing_producer = 0 if active else missing_producer + 1
                    if missing_producer >= 3:
                        raise RuntimeError(f"ALS producer stopped before completing day={day}")
                    time.sleep(20)
            invoke("prepare", "--family", family, "--day", str(day))
        for spec in [s for s in plan if s["family"] == family]:
            invoke("model", "--name", spec["name"])
    result = summarize(root)
    initial = result.filter(pl.col("name").is_in([s["name"] for s in plan]))
    if initial["train_queries"].n_unique() != 1:
        raise ValueError("Initial ablation changed the training query population")
    pairs = [
        ("A_light100", "B_memory100"),
        ("A_light100", "C_light300"),
        ("C_light300", "D_memory300"),
        ("C_light300", "E_als300"),
        ("D_memory300", "F_full300"),
        ("E_als300", "F_full300"),
        ("C_light300", "F_full300"),
    ]
    intervals = [compare(root, a, b, cfg["seed"]) for a, b in pairs]
    pl.DataFrame(intervals).write_csv(root / "paired_ablations.csv")
    joint = intervals[-1]
    wide = []
    if joint["delta_ndcg_10"] >= cfg["wide_min_delta_ndcg"] and joint["ci_low"] > 0:
        names = result.filter(pl.col("limit") == 300).head(cfg["wide_max_models"])["name"].to_list()
        wide = [{**s, "name": f"{s['name']}_500", "limit": 500} for s in plan if s["name"] in names]
    write_json(
        root / "wide_decision.json",
        {
            "joint_comparison": joint,
            "models": wide,
            "threshold": cfg["wide_min_delta_ndcg"],
            "decision_split": "validation",
        },
    )
    plan.extend(wide)
    write_json(root / "all_models.json", plan)
    for spec in wide:
        invoke("model", "--name", spec["name"])
    result = summarize(root)
    invoke("probe")
    routes = pl.read_csv(root / "probe/routes.csv")
    winner = next(s for s in plan if s["name"] == result["name"][0])
    profile = routes.filter(pl.col("name") == winner["name"])
    mean_candidates = profile["candidate_rows"].mean() / cfg["probe_queries"]
    bound = (
        max(0.0, 1 - 100 / mean_candidates)
        * profile["feature_seconds"].mean()
        / profile["batch_total_seconds"].mean()
    )
    cascade = bool(wide) and bound >= cfg["cascade_min_estimated_fraction_saved"]
    write_json(
        root / "cascade_decision.json",
        {
            "parent": winner,
            "try_cascade": cascade,
            "optimistic_full_batch_fraction_saved": bound,
            "threshold": cfg["cascade_min_estimated_fraction_saved"],
            "scope": "upper bound from proportional feature cost, excludes selector overhead",
        },
    )
    if cascade:
        # Train only if profiling gives room to recover its extra selection cost.
        parent = {**winner, "limit": 500}
        write_json(root / "cascade_parent.json", parent)
        invoke("cascade")
        plan.extend(json.loads((root / "cascade_models.json").read_text(encoding="utf-8")))
        write_json(root / "all_models.json", plan)
        invoke("probe")
        result = summarize(root)
    write_json(
        root / "selection.json",
        {
            "name": result["name"][0],
            "split": "validation",
            "metric": "ndcg_10_positive",
            "all_candidates_finalized": True,
            "control_opened": False,
        },
    )
    invoke("report")
    tracking = MlflowClient(tracking_uri="sqlite:///artifacts/baseline-v1/mlflow.db")
    selected = root / "models" / result["name"][0] / "model.json"
    info = json.loads(selected.read_text(encoding="utf-8"))
    tracking.log_artifacts(info["run_id"], str(root / "report"), artifact_path="report")
    for filename in [
        "contract.json",
        "comparison.csv",
        "selection.json",
        "paired_ablations.csv",
        "wide_decision.json",
        "cascade_decision.json",
    ]:
        tracking.log_artifact(info["run_id"], str(root / filename))
    write_json(
        root / "complete.json",
        {
            "best": result["name"][0],
            "control_days_opened": False,
            "report_executed": True,
            "models": len(plan),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action", default="run", choices=["run", "prepare", "model", "probe", "cascade", "report"]
    )
    parser.add_argument("--family", default="light")
    parser.add_argument("--day", type=int)
    parser.add_argument("--name")
    args = parser.parse_args()
    cfg = load_config()
    if args.action == "run":
        run(cfg)
        return
    freeze(cfg)
    root = Path(cfg["output_dir"])
    if args.action == "probe":
        from recsys.integration.probe import run as probe

        models = json.loads((root / "all_models.json").read_text(encoding="utf-8"))
        probe(cfg, models)
    elif args.action == "report":
        from recsys.integration.report import run as report

        report(cfg)
    else:
        data = Data(cfg)
        if args.action == "prepare":
            data.prepare(args.day, args.family)
        elif args.action == "cascade":
            from recsys.integration.cascade import run as cascade

            parent = json.loads((root / "cascade_parent.json").read_text(encoding="utf-8"))
            models = cascade(data, parent)
            write_json(root / "cascade_models.json", models)
        else:
            file = root / "all_models.json"
            specs = (
                json.loads(file.read_text(encoding="utf-8")) if file.exists() else initial_plan(cfg)
            )
            evaluate(data, next(s for s in specs if s["name"] == args.name))


if __name__ == "__main__":
    main()
