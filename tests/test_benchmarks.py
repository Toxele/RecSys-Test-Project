# ruff: noqa: E402
from types import SimpleNamespace

import polars as pl
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("catboost")
pytest.importorskip("lightgbm")

from recsys.baseline_data import DAY_US
from recsys.benchmarks.data import Data, fixed_candidates, pair_stats
from recsys.benchmarks.retrieval import SCHEMA, Writer, als_top, fuse


def test_fusion_deduplicates_items_and_respects_the_final_budget(tmp_path):
    def frame(ids):
        return pl.DataFrame(
            {
                "request_id": ["q"] * len(ids),
                "item_id": ids,
                "rank": list(range(1, len(ids) + 1)),
                "score": [1.0] * len(ids),
                "source": ["model"] * len(ids),
            },
            schema=SCHEMA,
        )

    combined = fuse([frame([10, 20]), frame([20, 30])], 60, 2)
    assert combined["item_id"].to_list() == [20, 10]
    path = tmp_path / "ranked.parquet"
    writer = Writer(path)
    writer.write(combined.head(1))
    writer.write(combined.tail(1))
    writer.close()
    assert pl.read_parquet(path).equals(combined)


def test_batched_als_scores_preserve_viewed_items_and_exclude_contacts_and_anchor():
    model = SimpleNamespace(
        user_factors=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        item_factors=np.array([[4.0, 1.0], [3.0, 2.0], [2.0, 3.0], [1.0, 4.0]], dtype=np.float32),
    )
    rows = [
        {"request_id": "a", "user_id": 1, "anchor_item_id": 10},
        {"request_id": "b", "user_id": 2, "anchor_item_id": 40},
        {"request_id": "cold", "user_id": 999, "anchor_item_id": 10},
    ]
    result = als_top(
        rows,
        np.array([10, 20, 30, 40]),
        (np.array([1, 2]), np.array([10, 20, 30, 40]), model),
        {1: {20}},
    )
    assert result["a"][0].tolist() == [30, 40]
    assert result["b"][0].tolist() == [30, 20, 10]
    assert "cold" not in result


def test_global_item_and_user_history_exclude_future_events(tmp_path):
    cutoff = -DAY_US
    events = pl.DataFrame(
        {
            "user_id": [1, 1, 2],
            "item_id": [10, 999, 20],
            "event_type": ["view"] * 3,
            "event_time_offset_us": [cutoff - 1, cutoff + 1, cutoff - 1],
        }
    )
    events.write_parquet(tmp_path / "history.parquet")
    data = Data.__new__(Data)
    data.raw = tmp_path
    data.output = tmp_path / "output"
    data.output.mkdir()
    assert data.history(-1, pl.DataFrame({"user_id": [1]}))["item_id"].to_list() == [10]
    stats = data.item_stats(-1)
    assert 999 not in stats["item_id"]
    assert stats.filter(pl.col("item_id") == 10)["views_7d"][0] == 1


def test_fixed_source_keeps_prior_views_but_excludes_messages_and_wrong_market():
    queries = pl.DataFrame(
        {
            "request_id": ["q"],
            "user_id": [1],
            "anchor_item_id": [10],
            "microcat_id": [7],
            "region_id": [8],
        }
    )
    catalog = pl.DataFrame(
        {
            "item_id": [10, 20, 30, 40],
            "microcat_id": [7] * 4,
            "region_id": [8, 8, 8, 9],
            "location_id": [5] * 4,
        }
    )
    stats = pl.DataFrame({"item_id": [10, 20, 30, 40], "views_7d": [4, 3, 2, 1]})
    events = pl.DataFrame(
        {
            "user_id": [1, 1],
            "item_id": [20, 30],
            "event_type": ["view", "view"],
            "event_time_offset_us": [-2, -1],
        }
    )
    ranked = fixed_candidates(
        queries, catalog, stats, pair_stats(events), pl.DataFrame({"user_id": [1], "item_id": [30]})
    )
    assert ranked["item_id"].to_list() == [20]


def test_negative_sampling_keeps_all_positives_and_fixed_query_groups():
    from recsys.benchmarks.training import sample_negatives

    frame = pl.DataFrame(
        {
            "request_id": ["a"] * 8 + ["b"] * 8,
            "item_id": list(range(16)),
            "label": [1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            "retrieval_score": list(range(16)),
        }
    )
    for hard in [False, True]:
        result = sample_negatives(frame, 4, 42, hard=hard)
        assert result["label"].sum() == 3
        assert set(result["request_id"]) == {"a", "b"}
        assert result.filter(pl.col("label") == 0).group_by("request_id").len()[
            "len"
        ].to_list() == [4, 4]
        assert result.unique(["request_id", "item_id"]).height == result.height
        assert result.equals(sample_negatives(frame, 4, 42, hard=hard))


def test_memory_efficient_catboost_input_preserves_numeric_and_categorical_features():
    from catboost import CatBoostClassifier

    from recsys.benchmarks.training import cat_pool

    frame = pl.DataFrame(
        {
            "request_id": ["a"] * 4,
            "label": [0, 1, 0, 1],
            "numeric": [0.0, 1.0, 0.0, 1.0],
            "microcat_id": ["one", "one", "two", "two"],
        }
    )
    pool = cat_pool(frame, ["numeric", "microcat_id"], grouped=False)
    model = CatBoostClassifier(
        iterations=2, verbose=False, allow_writing_files=False, thread_count=1
    )
    model.fit(pool)
    assert model.feature_names_ == ["numeric", "microcat_id"]
    assert len(model.predict(pool)) == 4


def test_fixed_features_match_legacy_algorithm_for_the_same_historical_query(tmp_path):
    from dataclasses import replace
    from pathlib import Path

    from recsys.baseline_data import FEATURE_SETS, BaselineConfig, prepare_snapshot
    from recsys.benchmarks.data import features
    from recsys.temporal import first_contacts, make_queries, make_targets

    cutoff = -DAY_US
    hour = DAY_US // 24
    history = pl.DataFrame(
        [
            (1, 10, "view", cutoff - 2 * hour),
            (1, 20, "view", cutoff - hour),
            (1, 10, "favorite", cutoff - hour),
            (1, 30, "view", cutoff - 3 * hour),
            (1, 30, "first_text_message", cutoff - hour),
            (1, 10, "first_text_message", cutoff + hour),
            (999, 40, "view", -28 * DAY_US),
            (999, 10, "view", cutoff + 1),
        ],
        schema=["user_id", "item_id", "event_type", "event_time_offset_us"],
        orient="row",
    )
    history = history.with_columns(
        pl.lit(7).alias("microcat_id"), pl.lit(8).alias("region_id"), pl.lit(9).alias("location_id")
    )
    catalog = pl.DataFrame(
        {
            "item_id": [10, 20, 30, 40],
            "microcat_id": [7] * 4,
            "region_id": [8] * 4,
            "location_id": [9] * 4,
        }
    )
    history.write_parquet(tmp_path / "history.parquet")
    catalog.write_parquet(tmp_path / "catalog.parquet")
    protocol = replace(
        BaselineConfig.load(Path("configs/experiments/baseline.toml")), data_dir=str(tmp_path)
    )
    _, _, old_features = prepare_snapshot(
        history.filter(pl.col("user_id") == 1), catalog, protocol, -1
    )
    past = history.filter((pl.col("user_id") == 1) & (pl.col("event_time_offset_us") <= cutoff))
    views = past.filter(pl.col("event_type") == "view").select(
        "user_id", "item_id", "event_time_offset_us"
    )
    queries = make_queries(views, catalog, -1)
    contacts = first_contacts(history.lazy()).collect().join(catalog, on="item_id")
    targets = make_targets(queries, contacts, -1)
    data = Data.__new__(Data)
    data.raw = tmp_path
    data.output = tmp_path / "out"
    data.output.mkdir()
    stats = data.item_stats(-1)
    candidates = fixed_candidates(
        queries,
        catalog,
        stats,
        pair_stats(past),
        contacts.filter(pl.col("first_contact_us") <= cutoff).select("user_id", "item_id"),
    )
    new_features = features(candidates, queries, targets, stats, past, catalog, -1)
    columns = ["request_id", "item_id", "label", *FEATURE_SETS["eda"]]
    expected = (
        old_features.join(queries.select("request_id"), on="request_id", how="semi")
        .select(columns)
        .sort("request_id", "item_id")
    )
    from polars.testing import assert_frame_equal

    assert_frame_equal(new_features.select(columns), expected, check_dtypes=False)


def test_source_signal_features_preserve_candidates_and_legacy_feature_definitions(tmp_path):
    from recsys.baseline_data import FEATURE_SETS
    from recsys.benchmarks.source_features import augment, register

    directory = tmp_path / "-1"
    directory.mkdir()
    pl.DataFrame(
        {"request_id": ["q", "q"], "item_id": [10, 30], "retrieval_score": [0.2, 0.1]}
    ).write_parquet(directory / "features_pool.parquet")
    for source in ["fixed", "personalized", "covisitation"]:
        ids = [10, 30] if source == "fixed" else [10, 20]
        pl.DataFrame(
            {
                "request_id": ["q", "q"],
                "item_id": ids,
                "rank": [1, 2],
                "score": [1.0, 0.5],
                "source": ["model", "fallback"],
            },
            schema=SCHEMA,
        ).write_parquet(directory / f"{source}.parquet")
    data = SimpleNamespace(
        output=tmp_path, protocol=SimpleNamespace(schedule=lambda: [(-1, "test")])
    )
    augment(data, "pool")
    frame = pl.read_parquet(directory / "features_pool_sources.parquet")
    assert frame["item_id"].to_list() == [10, 30]
    assert frame["source_personalized_rank"].to_list() == [1, 101]
    assert frame["source_personalized_native"].to_list() == [1, 0]
    original = list(FEATURE_SETS["no_week"])
    register()
    assert FEATURE_SETS["no_week"] == original
