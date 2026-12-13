import math

import polars as pl
import pytest

from recsys.baseline_data import DAY_US
from recsys.error_analysis.features import CONTEXT, GEO, build


def fixture():
    events = pl.DataFrame(
        {
            "user_id": [1, 1, 1, 1],
            "item_id": [10, 10, 20, 30],
            "event_type": ["view"] * 4,
            "event_time_offset_us": [-DAY_US, -DAY_US // 2, -2 * DAY_US, -DAY_US],
            "microcat_id": [1, 1, 1, 2],
            "region_id": [1] * 4,
            "location_id": [1, 1, 2, 3],
        }
    )
    queries = pl.DataFrame(
        {
            "request_id": ["q"],
            "user_id": [1],
            "microcat_id": [1],
            "region_id": [1],
            "anchor_location_id": [1],
        }
    )
    candidates = pl.DataFrame({"request_id": ["q", "q"], "item_id": [20, 40]})
    catalog = pl.DataFrame({"item_id": [20, 40], "location_id": [2, 4]})
    return events, queries, candidates, catalog


def test_geography_counts_unique_items_and_preserves_fixed_candidates():
    events, queries, candidates, catalog = fixture()
    result = build(events, queries, candidates, catalog, 0, 14).sort("item_id")
    assert result.height == 2
    assert result["candidate_location_share"].to_list() == [0.5, 0.0]
    assert result["candidate_location_seen"].to_list() == [1, 0]
    assert result["candidate_location_recency_hours"].to_list() == [48.0, 10000.0]
    assert result["market_location_entropy"][0] == pytest.approx(math.log(2))
    assert result["market_interest_share"][0] == pytest.approx(2 / 3)
    assert result["market_view_items"].to_list() == [2, 2]
    assert not result.select(pl.any_horizontal(pl.col([*GEO, *CONTEXT]).is_null()).any()).item()


def test_diagnostic_features_reject_future_events_and_missing_catalog_items():
    events, queries, candidates, catalog = fixture()
    with pytest.raises(ValueError, match="Future"):
        build(
            events.with_columns(pl.lit(1).alias("event_time_offset_us")),
            queries,
            candidates,
            catalog,
            0,
            14,
        )
    with pytest.raises(ValueError, match="changed candidates"):
        build(events, queries, candidates, catalog.head(1), 0, 14)


def test_als_scores_ignore_fallbacks_and_keep_unknowns_explicitly_missing():
    from recsys.error_analysis.features import source_scores

    source = pl.DataFrame(
        {
            "request_id": ["q"] * 3,
            "item_id": [1, 2, 3],
            "score": [0.2, 0.1, 1000.0],
            "source": ["model", "model", "fallback"],
        }
    )
    candidates = pl.DataFrame({"request_id": ["q"] * 4, "item_id": [1, 2, 3, 4]})
    result = source_scores(source, candidates).sort("item_id")
    assert result["als_raw_score"].to_list() == [0.2, 0.1, 0.0, 0.0]
    assert result["als_query_normalized"][0] == pytest.approx(1.0)
    assert result["als_gap_to_best"].to_list() == [0.0, -0.1, 0.0, 0.0]
