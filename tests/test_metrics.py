import math

import polars as pl
import pytest

from recsys.metrics import query_metrics, summarize_metrics


def test_missing_relevant_candidate_remains_in_ideal_denominator():
    queries = pl.DataFrame({"request_id": ["q"], "user_id": [7]})
    targets = pl.DataFrame({"request_id": ["q", "q"], "item_id": [1, 99]})
    ranked = pl.DataFrame({"request_id": ["q", "q"], "item_id": [1, 2], "rank": [1, 2]})
    result = query_metrics(queries, targets, ranked)
    assert result["ndcg_10"][0] == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert result["recall_100"][0] == 0.5


def test_empty_predictions_and_zero_target_queries_are_retained():
    queries = pl.DataFrame({"request_id": ["target", "empty"], "user_id": [7, 8]})
    targets = pl.DataFrame({"request_id": ["target"], "item_id": [1]})
    ranked = pl.DataFrame(schema={"request_id": pl.String, "item_id": pl.Int64, "rank": pl.Int64})
    result = query_metrics(queries, targets, ranked)
    summary = summarize_metrics(result)
    assert summary["queries"] == 2
    assert summary["queries_with_targets"] == 1
    assert summary["ndcg_10"] == 0
    assert summary["recall_100"] == 0
