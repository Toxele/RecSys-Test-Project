import polars as pl
import pytest

from recsys.baseline_data import DAY_US
from recsys.representations.run import SOURCES, miss_reason, query_context


def test_query_context_uses_only_views_and_strict_window_boundaries():
    q = pl.DataFrame({"request_id": ["q"], "user_id": [1], "microcat_id": [1], "region_id": [1]})
    events = pl.DataFrame(
        {
            "user_id": [1] * 4,
            "item_id": [10, 20, 30, 40],
            "microcat_id": [1, 2, 1, 1],
            "region_id": [1] * 4,
            "event_type": ["view", "view", "view", "favorite"],
            "event_time_offset_us": [-1, -2, -DAY_US, -1],
        }
    )
    result = query_context(events, q, 0)
    assert result["market_share_24h"].item() == 0.5
    assert result["market_items_14d"].item() == 2
    assert result["market_recency_hours"].item() == pytest.approx(1 / 3_600_000_000)
    with pytest.raises(ValueError, match="Future"):
        query_context(events.with_columns(pl.lit(1).alias("event_time_offset_us")), q, 0)


def test_miss_categories_distinguish_retrieval_and_fusion_losses():
    frame = pl.DataFrame(
        {
            "target_type": ["no_events", "others", "others", "others", "others", "personal"],
            "found_als": [False, True, True, False, False, False],
            "in_final300": [False, True, False, True, False, False],
            **{
                f"found_{name}": [
                    False,
                    False,
                    False,
                    name == "covisitation",
                    name == "memory",
                    False,
                ]
                for name in SOURCES
            },
        }
    )
    assert frame.with_columns(miss_reason())["reason"].to_list() == [
        "no_events",
        "als_kept",
        "als_displaced",
        "other_kept",
        "other_displaced",
        "not_found_known",
    ]
