from __future__ import annotations

import json

import polars as pl

from recsys.baseline import rank_predictions
from recsys.expanded.cascade import temporal_folds
from recsys.expanded.config import write_json
from recsys.expanded.pools import coverage
from recsys.integration.data import KEYS, Data
from recsys.integration.models import evaluate, fit, predict


def run(data: Data, winner: dict) -> list[dict]:
    family, memory = winner["family"], winner["memory"]
    label = f"{family}_{int(memory)}"
    folds = temporal_folds(data.cfg["train_days"], 5, 4)
    write_json(
        data.root / "oof_folds.json",
        [{"train_days": fold.train_days, "predict_days": fold.predict_days} for fold in folds],
    )
    final = {
        "name": f"selector_{label}_final",
        "family": family,
        "memory": memory,
        "limit": 500,
        "days": data.cfg["train_days"],
        "selector": True,
    }
    schedule = []
    for i, fold in enumerate(folds):
        selector = {**final, "name": f"selector_{label}_fold{i}", "days": fold.train_days}
        schedule.extend((day, selector) for day in fold.predict_days)
    schedule.extend((day, final) for day in data.cfg["validation_days"])
    records = []
    for day, selector in schedule:
        path = data.root / str(day) / f"selected_{label}.parquet"
        marker = path.with_suffix(".complete.json")
        if marker.exists():
            records.append(json.loads(marker.read_text(encoding="utf-8")))
            continue
        if max(selector["days"]) + 1 > day:
            raise ValueError("Future training label in selector")
        model, info = fit(data, selector)
        frame = data.frame(day, selector, cheap=True)
        chosen = rank_predictions(frame, predict(model, frame, info, data.cfg["threads"]))
        pool = data.pool(day, family, memory, 500)
        selected = pool.drop("rank").join(
            chosen.filter(pl.col("rank") <= 100).select(*KEYS, "rank"), on=KEYS
        )
        targets = pl.read_parquet(data.raw.legacy / str(day) / "targets.parquet")
        before, after = coverage(targets, pool, 500), coverage(targets, selected, 100)
        selected.write_parquet(path)
        record = {
            "day": day,
            "selector": selector["name"],
            "last_training_label_day": max(selector["days"]) + 1,
            "recall_before": before["candidate_recall"].mean(),
            "recall_after": after["candidate_recall"].mean(),
            "oracle_after": after["oracle_ndcg_10"].mean(),
        }
        write_json(marker, record)
        records.append(record)
    pl.DataFrame(records).write_csv(data.root / "selector_coverage.csv")
    days = [day for fold in folds for day in fold.predict_days]
    matched = {
        "name": f"matched500_{label}",
        "family": family,
        "memory": memory,
        "limit": 500,
        "days": days,
    }
    cascaded = {
        "name": f"cascade100_{label}",
        "family": family,
        "memory": memory,
        "limit": 100,
        "days": days,
        "cascade": True,
        "selector_name": final["name"],
    }
    for spec in [matched, cascaded]:
        evaluate(data, spec)
    return [matched, cascaded]
