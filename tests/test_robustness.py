import polars as pl
import pytest

from recsys.metrics import query_metrics
from recsys.robustness import small_training, validate_folds
from recsys.robustness_analysis import target_contributions


def test_training_labels_must_mature_before_evaluation():
    validate_folds([{"name": "ok", "train_days": [-5, -4], "evaluation_days": [-3, -2]}])
    with pytest.raises(ValueError, match="mature"):
        validate_folds([{"name": "bad", "train_days": [-4, -3], "evaluation_days": [-3]}])
    with pytest.raises(ValueError, match="overlap"):
        validate_folds(
            [
                {"name": "a", "train_days": [-5], "evaluation_days": [-3]},
                {"name": "b", "train_days": [-4], "evaluation_days": [-3]},
            ]
        )


def test_size_check_keeps_complete_groups_and_exact_positive_count():
    source = pl.DataFrame(
        {
            "request_id": [f"q{i}" for i in range(60) for _ in range(3)],
            "item_id": [1, 2, 3] * 60,
            "label": [int(i % 2 == 0 and j == 0) for i in range(60) for j in range(3)],
        }
    )
    sample = small_training(source, 10, 42)
    assert sample.filter(pl.col("label") > 0)["request_id"].n_unique() == 10
    assert sample.group_by("request_id").len()["len"].unique().to_list() == [3]
    assert sample["request_id"].n_unique() > 10
    assert sample.equals(small_training(source.reverse(), 10, 42))
    with pytest.raises(ValueError, match="Not enough"):
        small_training(source, 31, 42)


def test_target_decomposition_keeps_missed_targets_in_idcg():
    queries = pl.DataFrame({"request_id": ["a", "b"], "user_id": [1, 2]})
    targets = pl.DataFrame(
        {"request_id": ["a", "a", "b"], "item_id": [1, 2, 3], "kind": ["seen", "cold", "cold"]}
    )
    ranked = pl.DataFrame({"request_id": ["a", "b"], "item_id": [1, 5], "rank": [1, 1]})
    metrics = query_metrics(queries, targets.select("request_id", "item_id"), ranked)
    parts = target_contributions(metrics, ranked, targets, "kind")
    assert parts["contribution"].sum() == pytest.approx(metrics["ndcg_10"].sum())
    assert parts.filter(pl.col("kind") == "cold")["contribution"].sum() == 0
    assert parts["contribution"].sum() < 1
