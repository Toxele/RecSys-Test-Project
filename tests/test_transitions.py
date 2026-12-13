import polars as pl
import pytest

from recsys.baseline_data import DAY_US
from recsys.transitions.graph import FEATURES, consecutive_views, fit, pair_features, retrieve


def test_consecutive_views_keep_direction_and_do_not_bridge_ties_or_other_users():
    views = pl.DataFrame(
        {
            "user_id": [1, 1, 1, 1, 1, 1, 2, 2],
            "item_id": [10, 20, 30, 40, 50, 60, 70, 80],
            "event_time_offset_us": [0, 60, 120, 120, 180, 2_000_000_000, 0, 60],
        }
    )
    edges = consecutive_views(views, 30)
    assert set(edges.select("from_item", "item_id").iter_rows()) == {(10, 20), (70, 80)}


def test_dated_graph_counts_buyers_once_and_excludes_future_and_old_endpoints():
    edges = pl.DataFrame(
        {
            "user_id": [1, 1, 2, 3, 4],
            "from_item": [10] * 5,
            "item_id": [20] * 5,
            "from_us": [-200, -100, -100, 1, -8 * DAY_US],
            "event_time_offset_us": [-150, -50, -50, 2, -7 * DAY_US + 1],
        }
    )
    cfg = {"window_days": 7, "half_life_days": 3, "shrinkage": 5}
    graph = fit(edges, 0, cfg)
    assert graph["users"].to_list() == [2]
    queries = pl.DataFrame({"request_id": ["A", "B"], "anchor_item_id": [10, 20]})
    pool = pl.DataFrame({"request_id": ["A", "B"], "item_id": [20, 10]})
    features = pair_features(queries, pool, graph).sort("request_id")
    assert features[FEATURES[0]].to_list() == pytest.approx([1.0986122887, 0])
    assert features[FEATURES[1]].to_list() == pytest.approx([0, 1.0986122887])
    assert features[FEATURES[2]][0] > 0
    assert features[FEATURES[2]][1] == 0


def test_retrieval_excludes_contacts_foreign_markets_and_anchor():
    graph = pl.DataFrame(
        {
            "from_item": [10] * 4,
            "item_id": [10, 20, 30, 40],
            "users": [2] * 4,
            "probability": [0.4, 0.3, 0.2, 0.1],
        }
    )
    queries = pl.DataFrame(
        {
            "request_id": ["q"],
            "user_id": [1],
            "anchor_item_id": [10],
            "microcat_id": [5],
            "region_id": [6],
        }
    )
    catalog = pl.DataFrame(
        {"item_id": [10, 20, 30, 40], "microcat_id": [5, 5, 9, 5], "region_id": [6] * 4}
    )
    contacts = pl.DataFrame({"user_id": [1], "item_id": [20]})
    output = retrieve(queries, graph, catalog, contacts, {"minimum_users": 2, "source_limit": 100})
    assert output["item_id"].to_list() == [40]


def test_retrieval_comparison_accepts_raw_int32_and_cached_int64_ids(tmp_path, monkeypatch):
    import json

    from recsys.transitions import prepare

    monkeypatch.chdir(tmp_path)
    legacy = tmp_path / "artifacts/research-v1/-4"
    legacy.mkdir(parents=True)
    pl.DataFrame({"request_id": ["q"], "item_id": pl.Series([20], dtype=pl.Int32)}).write_parquet(
        legacy / "targets.parquet"
    )
    base = pl.DataFrame({"request_id": ["q"], "item_id": [20], "score": [0.1]})
    source = pl.DataFrame(
        {
            "request_id": ["q"],
            "item_id": pl.Series([20], dtype=pl.Int32),
            "rank": [1],
            "score": [0.2],
        }
    )
    monkeypatch.setattr(prepare, "base_pool", lambda day: base)
    output = tmp_path / "output"
    (output / "-4").mkdir(parents=True)
    q = pl.DataFrame({"request_id": ["q"], "user_id": [1]})
    prepare.evaluate_retrieval({"output_dir": str(output)}, -4, q, source)
    result = json.loads((output / "-4/retrieval.json").read_text())
    assert result["updated"] == 1
    assert result["baseline"] == 1
    assert result["unbudgeted_union"] == 1
