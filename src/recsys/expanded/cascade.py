from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import polars as pl

from recsys.baseline import rank_predictions
from recsys.expanded.config import write_json
from recsys.expanded.data import ExpandedData
from recsys.expanded.models import ModelSpec, fit, light_frame, predict
from recsys.expanded.pools import assemble_features, coverage, prepare_pool
from recsys.expanded.resources import measure


@dataclass(frozen=True)
class TemporalFold:
    train_days: list[int]
    predict_days: list[int]


def temporal_folds(days: list[int], warmup: int, block: int) -> list[TemporalFold]:
    if days != sorted(set(days)) or not 1 <= warmup < len(days) or block < 1:
        raise ValueError("Invalid chronological selector schedule")
    result = []
    for start in range(warmup, len(days), block):
        predicted = days[start : start + block]
        trained = [day for day in days[:start] if day + 1 <= predicted[0]]
        if not trained or max(trained) + 1 > min(predicted):
            raise ValueError("Selector training labels overlap prediction cutoffs")
        result.append(TemporalFold(trained, predicted))
    return result


def selected_pool(pool: pl.DataFrame, selection: pl.DataFrame) -> pl.DataFrame:
    if selection.select("request_id", "item_id").is_duplicated().any():
        raise ValueError("Duplicate selected candidate")
    if selection.group_by("request_id").len()["len"].max() > 100:
        raise ValueError("Selector exceeded the registered budget")
    result = pool.drop("rank").join(
        selection.select("request_id", "item_id", pl.col("rank").alias("rank")),
        on=["request_id", "item_id"],
    )
    if result.height != selection.height:
        raise ValueError("Selector introduced a candidate outside its input pool")
    return result


def prepare_day(data: ExpandedData, family: str, day: int, selector: ModelSpec) -> None:
    tag = f"cascade_{family}"
    path = data.feature_path(day, tag)
    completed = path.with_suffix(".complete.json")
    if path.exists() and completed.exists():
        info = json.loads(completed.read_text(encoding="utf-8"))
        if info["selector"] != selector.name:
            raise ValueError("Saved selector candidates belong to a different temporal fold")
        return
    if max(selector.days) + 1 > day:
        raise ValueError("Future training label in selector")
    model, metadata = fit(data, selector)
    frame = light_frame(data, day, family)
    with measure(
        data.output, "score_selector", day=day, model=selector.name, rows=frame.height
    ) as cost:
        scores = predict(model, frame, metadata, data.config.threads)
        chosen = rank_predictions(frame, scores).filter(pl.col("rank") <= 100)
    pool = pl.read_parquet(prepare_pool(data, day, family))
    selected = selected_pool(pool, chosen)
    _, targets, _ = data.selected(day)
    before = coverage(targets, pool, 500)
    after = coverage(targets, selected, 100)
    with measure(
        data.output, "assemble_cascade_features", day=day, family=family, rows=selected.height
    ):
        features = assemble_features(data, day, selected)
        temporary = path.with_suffix(".tmp.parquet")
        features.write_parquet(temporary)
        temporary.replace(path)
    selected.write_parquet(data.output / str(day) / f"selected_{family}.parquet")
    write_json(
        completed,
        {
            "selector": selector.name,
            "selector_train_days": selector.days,
            "last_training_target_day": max(selector.days) + 1,
            "prediction_day": day,
            "rows_before": pool.height,
            "rows_after": selected.height,
            "positive_queries": before.height,
            "recall_before": before["candidate_recall"].mean(),
            "recall_after": after["candidate_recall"].mean(),
            "oracle_after": after["oracle_ndcg_10"].mean(),
            "selector_cost": cost,
        },
    )


def prepare(data: ExpandedData, family: str, split: str = "validation") -> list[int]:
    folds = temporal_folds(
        data.protocol.train_days,
        data.expanded.selector_warmup_days,
        data.expanded.selector_block_days,
    )
    final = ModelSpec(
        f"{family}_selector_final", family, 500, data.protocol.train_days, selector=True
    )
    if split == "validation":
        write_json(data.output / "oof_folds.json", [asdict(fold) for fold in folds])
        for index, fold in enumerate(folds):
            selector = ModelSpec(
                f"{family}_selector_fold_{index}", family, 500, fold.train_days, selector=True
            )
            for day in fold.predict_days:
                prepare_day(data, family, day, selector)
        days = data.protocol.validation_days
    else:
        if not (data.output / "selection.json").exists():
            raise ValueError("Freeze validation selection before preparing control predictions")
        days = data.protocol.test_days
    for day in days:
        prepare_day(data, family, day, final)
    return [day for fold in folds for day in fold.predict_days]
