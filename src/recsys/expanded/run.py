from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import psutil
from mlflow import MlflowClient

from recsys.benchmarks.data import ResearchConfig
from recsys.expanded.cascade import temporal_folds
from recsys.expanded.config import ExpandedConfig, freeze, write_json
from recsys.expanded.models import ModelSpec
from recsys.temporal import TemporalConfig


def model_plan(config: ExpandedConfig, family: str, days: list[int]) -> dict[str, Any]:
    folds = temporal_folds(days, config.selector_warmup_days, config.selector_block_days)
    matched_days = [day for fold in folds for day in fold.predict_days]
    families = ["light", "als"] if family == "als" else ["light"]
    models = [ModelSpec("baseline_direct_100", "baseline", 100, days)]
    models.extend(
        ModelSpec(f"{source}_direct_{limit}", source, limit, days)
        for source in families
        for limit in config.candidate_limits
    )
    models.extend(
        [
            ModelSpec(f"{family}_matched_500", family, 500, matched_days),
            ModelSpec(
                f"{family}_cascade_100", family, 100, matched_days, feature_tag=f"cascade_{family}"
            ),
        ]
    )
    return {
        "models": [asdict(spec) for spec in models],
        "selected_family": family,
        "sampling": "all positives and up to 20 hash-random negatives per training query",
        "evaluation": "full unsampled candidate lists; all original eligible targets",
        "cascade_feature_policy": "source-only selector, full features assembled after selection",
        "matched_control": "same ranker training dates, features, loss and negative policy",
        "decision": "choose model by positive-query validation NDCG, then open control days",
        "baseline_reference": "frozen research-v1 source-aware CatBoost is eligible to remain best",
        "hyperparameter_search": False,
    }


def summary(root: Path, split: str) -> pl.DataFrame:
    paths = sorted((root / "models").glob(f"*/{split}.csv"))
    rows = pl.concat([pl.read_csv(path) for path in paths])
    weighted = ["ndcg_10_positive", "candidate_recall", "oracle_ndcg_10", "recall_100_positive"]
    return (
        rows.group_by("name", "family", "limit")
        .agg(
            pl.col("queries", "queries_with_targets", "candidate_rows").sum(),
            ((pl.col("ndcg_10") * pl.col("queries")).sum() / pl.col("queries").sum()).alias(
                "ndcg_10"
            ),
            *[
                (
                    (pl.col(key) * pl.col("queries_with_targets")).sum()
                    / pl.col("queries_with_targets").sum()
                ).alias(key)
                for key in weighted
            ],
            pl.col("fit_seconds", "train_groups", "train_rows").first(),
            pl.col("score_seconds").sum(),
            pl.col("score_peak_rss_bytes").max(),
        )
        .sort("ndcg_10_positive", descending=True)
    )


def wait_for_preparation(root: Path) -> None:
    marker = root / "light_producer.json"
    if not marker.exists() or (root / "light_features_ready.json").exists():
        return
    info = json.loads(marker.read_text(encoding="utf-8"))
    while True:
        try:
            process = psutil.Process(info["pid"])
            if abs(process.create_time() - info["created"]) > 0.01 or info[
                "command"
            ] not in " ".join(process.cmdline()):
                return
        except psutil.NoSuchProcess:
            return
        time.sleep(3)


def run(config: ExpandedConfig, config_path: Path) -> None:
    from recsys.expanded.worker import TRAINING_MODULES

    root = Path(config.output_dir)
    freeze(config, "training", TRAINING_MODULES)
    baseline = ResearchConfig.load(Path(config.baseline_config))
    protocol = TemporalConfig.load(Path(baseline.protocol_config))
    if not (root / "selected_family.json").exists():
        from recsys.expanded.audit import run as audit

        audit(config)
    family = json.loads((root / "selected_family.json").read_text(encoding="utf-8"))["family"]
    plan = model_plan(config, family, protocol.train_days)
    plan_path = root / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Registered experiment plan changed")
    write_json(plan_path, plan)

    def job(action: str, **arguments: str | int) -> None:
        command = [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "recsys.expanded.worker",
            "--config",
            str(config_path),
            "--action",
            action,
        ]
        for key, value in arguments.items():
            command.extend([f"--{key}", str(value)])
        print("Stage:", action, arguments, flush=True)
        subprocess.run(command, check=True)

    wait_for_preparation(root)
    families = ["light", "als"] if family == "als" else ["light"]
    for source in families:
        for day in [*protocol.train_days, *protocol.validation_days]:
            path = root / str(day) / f"features_{source}.complete.json"
            if not path.exists():
                job("prepare", family=source, day=day)
        for row in plan["models"]:
            if row["feature_tag"] or row["name"].endswith("matched_500"):
                continue
            if row["family"] not in [source, "baseline"]:
                continue
            if not (root / "models" / row["name"] / "validation.csv").exists():
                job("model", name=row["name"])
    job("cascade", family=family)
    for row in plan["models"]:
        if not (root / "models" / row["name"] / "validation.csv").exists():
            job("model", name=row["name"])
    validated = summary(root, "validation")
    validated.write_csv(root / "ranking_validation.csv")
    old = (
        pl.read_csv(Path(baseline.output_dir) / "ranking_summary.csv")
        .filter(
            (pl.col("split") == "validation")
            & (pl.col("name") == "weighted_p2_f1_sources_classifier_source_signals")
        )
        .row(0, named=True)
    )
    best = validated.row(0, named=True)
    decision = {
        "chosen": best["name"]
        if best["ndcg_10_positive"] > old["ndcg_10_positive"]
        else old["name"],
        "origin": "expanded" if best["ndcg_10_positive"] > old["ndcg_10_positive"] else "baseline",
        "best_expanded": best,
        "frozen_baseline_validation_ndcg": old["ndcg_10_positive"],
        "criterion": "positive-query validation NDCG, no control results used for selection",
        "fixed_utc": datetime.now(UTC).isoformat(),
    }
    if not (root / "selection.json").exists():
        write_json(root / "selection.json", decision)
    else:
        saved = json.loads((root / "selection.json").read_text(encoding="utf-8"))
        if saved["chosen"] != decision["chosen"]:
            raise ValueError("Validation choice changed after the control gate was opened")
    print("Selection fixed:", decision["chosen"], flush=True)
    for source in families:
        for day in protocol.test_days:
            if not (root / str(day) / f"features_{source}.complete.json").exists():
                job("prepare", family=source, day=day)
    job("cascade", family=family, split="test")
    for row in plan["models"]:
        if not (root / "models" / row["name"] / "test.csv").exists():
            job("model", name=row["name"], split="test")
    summary(root, "test").write_csv(root / "ranking_test.csv")
    from recsys.expanded.audit import run as audit

    audit(config, "test")
    job("diagnostics", family=family)
    job("probe", family=family)
    job("report", family=family)
    tracking = MlflowClient(tracking_uri=baseline.tracking_uri)
    for path in (root / "models").glob("*/model.json"):
        run_id = json.loads(path.read_text(encoding="utf-8"))["run_id"]
        for name in [
            "plan.json",
            "selection.json",
            "ranking_validation.csv",
            "ranking_test.csv",
            "contract_training.json",
        ]:
            tracking.log_artifact(run_id, str(root / name), artifact_path="expanded_study")
    experiment = tracking.get_experiment_by_name(config.name)
    run_info = tracking.create_run(
        experiment.experiment_id, tags={"mlflow.runName": "study_summary"}
    )
    for path in root.glob("*.json"):
        tracking.log_artifact(run_info.info.run_id, str(path))
    for path in root.glob("*.csv"):
        tracking.log_artifact(run_info.info.run_id, str(path))
    tracking.log_artifacts(run_info.info.run_id, str(root / "source"), artifact_path="source")
    tracking.log_artifacts(run_info.info.run_id, str(root / "report"), artifact_path="report")
    tracking.set_terminated(run_info.info.run_id, status="FINISHED")
    write_json(
        root / "complete.json",
        {
            "complete": True,
            "chosen": decision["chosen"],
            "models": len(plan["models"]),
            "summary_run_id": run_info.info.run_id,
        },
    )
    print("Expanded-pool study completed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/expanded.toml"))
    args = parser.parse_args()
    run(ExpandedConfig.load(args.config), args.config)


if __name__ == "__main__":
    main()
