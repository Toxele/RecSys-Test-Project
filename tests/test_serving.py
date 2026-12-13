import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from recsys.als_features.factors import FEATURES
from recsys.baselines.common import ClassicConfig
from recsys.integration.data import COLUMNS
from recsys.serving.audit import audit, write_answer
from recsys.serving.model import Profile, sha256


@pytest.fixture
def tiny_profile(tmp_path):
    columns = [*COLUMNS, *FEATURES]
    values = np.random.default_rng(42).normal(size=(24, len(columns)))
    model = lgb.train(
        {"objective": "binary", "num_threads": 1, "verbosity": -1, "min_data_in_leaf": 1},
        lgb.Dataset(values, label=[0, 1] * 12, feature_name=columns),
        num_boost_round=2,
    )
    model_path = tmp_path / "model.txt"
    metadata_path = tmp_path / "model.json"
    model.save_model(str(model_path))
    metadata_path.write_text(
        json.dumps(
            {
                "columns": columns,
                "categories": {"microcat_id": {"9": 0}, "region_id": {"7": 0}},
            }
        )
    )
    path = tmp_path / "quality.toml"
    release = tmp_path / "release.json"
    release.write_text(
        json.dumps(
            {
                "format": 1,
                "model_file": "model.txt",
                "metadata_file": "model.json",
                "files": {"model.txt": sha256(model_path), "model.json": sha256(metadata_path)},
            }
        )
    )
    path.write_text(
        f'release = "{release.as_posix()}"\ncandidate_limit = 300\nfull_als_similarities = true\n'
    )
    data = pl.DataFrame({c: [0.1, 0.2] for c in columns}).with_columns(
        pl.Series("microcat_id", ["9", "unknown"]), pl.lit("7").alias("region_id")
    )
    return path, data, metadata_path


def test_frozen_profile_scores_unknown_categories_and_requires_all_als_features(tiny_profile):
    path, data, _ = tiny_profile
    profile = Profile(path)
    assert np.isfinite(profile.score(data)).all()
    with pytest.raises(ValueError, match="Missing"):
        profile.score(data.drop(FEATURES[3]))
    with pytest.raises(ValueError, match="Non-finite"):
        profile.score(data.with_columns(pl.lit(float("inf")).alias(FEATURES[0])))


def test_profile_rejects_changed_metadata(tiny_profile):
    path, _, metadata = tiny_profile
    metadata.write_text("{}")
    with pytest.raises(ValueError, match="metadata checksum"):
        Profile(path)


def test_full_hot_request_retrieves_builds_features_and_excludes_anchor_and_contact(tiny_profile):
    from recsys.serving.hot import Market, request

    classic = ClassicConfig.load(Path("configs/experiments/classic.toml"))
    catalog = pl.DataFrame(
        {
            "item_id": [10, 20, 30, 40, 50, 60],
            "location_id": [1] * 6,
            "microcat_id": [9] * 6,
            "region_id": [7] * 6,
        }
    )
    mapping = pl.DataFrame({"market_id": [0], "microcat_id": [9], "region_id": [7]}).with_columns(
        pl.col("market_id").cast(pl.UInt32)
    )
    events = pl.DataFrame(
        {
            "user_id": [1, 1, 1],
            "item_id": [10, 20, 30],
            "event_type": ["view", "view", "first_text_message"],
            "event_time_offset_us": [-3000000, -2000000, -1000000],
            "microcat_id": [9] * 3,
            "region_id": [7] * 3,
            "location_id": [1] * 3,
        }
    )
    interactions = pl.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 2],
            "item_id": [10, 20, 30, 10, 40, 50],
            "day": [-1] * 6,
            "last_us": [-1000000] * 6,
            "strength": [1.0] * 6,
        }
    )
    market = Market(catalog, interactions, np.array([10, 20, 30]), classic, 0)
    query = pl.DataFrame(
        {
            "request_id": ["hot"],
            "user_id": [1],
            "anchor_item_id": [10],
            "anchor_view_offset_us": [-3000000],
            "microcat_id": [9],
            "region_id": [7],
            "anchor_location_id": [1],
            "market_id": [0],
            "cutoff_day": [0],
        }
    )
    anchors = {
        10: {
            key: query[key][0]
            for key in ("microcat_id", "region_id", "anchor_location_id", "market_id", "cutoff_day")
        }
    }
    stats = pl.DataFrame(
        {
            "item_id": catalog["item_id"],
            **{
                name: [1] * 6
                for name in (
                    "views_7d",
                    "favorites_7d",
                    "messages_7d",
                    "views_1d",
                    "messages_1d",
                    "views_same_phase",
                )
            },
        }
    )
    timings, output = request(
        query,
        anchors,
        {(1,): events},
        {1: {30}},
        {(9, 7): market},
        mapping,
        stats,
        classic,
        Profile(tiny_profile[0]),
    )
    assert set(output) == {20, 40, 50, 60}
    assert timings["candidates"] == 4
    assert (
        timings["total"]
        >= sum(
            timings[name]
            for name in ("history", "retrieval", "features", "score", "filter_serialize")
        )
        - 1e-9
    )


def test_anchor_swap_changes_pair_signals_and_keeps_user_similarity_fixed():
    from recsys.als_features.factors import frame, similarities
    from recsys.baselines.covisitation.model import fit_neighbors

    # Separate audiences connect A to C and B to D.
    rows = [
        (user, item, -1, -1000000)
        for user in range(100)
        for item in ([10, 30] if user < 50 else [20, 40])
    ]
    interactions = pl.DataFrame(rows, schema=["user_id", "item_id", "day", "last_us"], orient="row")
    graph = fit_neighbors(
        interactions,
        np.array([30, 40]),
        np.array([10, 20]),
        ClassicConfig.load(Path("configs/experiments/classic.toml")),
        0,
    )
    assert graph[10][0].tolist() == [30]
    assert graph[20][0].tolist() == [40]
    assert graph[10][1][0] > 0
    assert graph[20][1][0] > 0

    queries = pl.DataFrame(
        {
            "request_id": ["A", "B"],
            "user_id": [1, 1],
            "anchor_item_id": [10, 20],
            "microcat_id": [9, 9],
            "region_id": [7, 7],
        }
    )
    pool = pl.DataFrame({"request_id": ["A", "A", "B", "B"], "item_id": [30, 40, 30, 40]})
    markets = pl.DataFrame({"market_id": [0], "microcat_id": [9], "region_id": [7]})
    users = frame(0, np.array([1]), np.array([[0.5, 0.5]], dtype=np.float32), "user")
    items = frame(
        0,
        np.array([10, 20, 30, 40]),
        np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32),
        "item",
    )
    result = similarities(queries, pool, markets, users, items, batch_rows=2).sort(
        "request_id", "item_id"
    )
    assert result[FEATURES[0]].to_list() == [0.5] * 4
    assert result[FEATURES[1]].to_list() == [1, 0, 0, 1]
    assert result[FEATURES[2]].to_list() == [1] * 4
    assert result[FEATURES[3]].to_list() == [1] * 4


def audit_inputs():
    catalog = pl.DataFrame({"item_id": [1, 2, 3, 4], "microcat_id": [9] * 4, "region_id": [7] * 4})
    queries = pl.DataFrame(
        {
            "request_id": ["q"],
            "user_id": [5],
            "anchor_item_id": [1],
            "microcat_id": [9],
            "region_id": [7],
        }
    )
    contacts = pl.DataFrame({"user_id": [5], "item_id": [2]})
    top = pl.DataFrame({"request_id": ["q", "q"], "item_id": [3, 4], "rank": [1, 2]})
    return queries, top, catalog, contacts


def test_export_accepts_only_objectively_short_lists_and_preserves_csv_order(tmp_path):
    queries, top, catalog, contacts = audit_inputs()
    report = audit(queries, top, catalog, contacts)
    assert report["short_lists"] == [{"request_id": "q", "eligible": 2, "returned": 2}]
    write_answer(queries, top.reverse(), tmp_path / "answer.csv")
    assert (tmp_path / "answer.csv").read_text().splitlines() == ["request_id,item_ids", "q,3 4"]
    with pytest.raises(ValueError, match="shortage"):
        audit(queries, top.head(1), catalog, contacts)


@pytest.mark.parametrize("item,reason", [(1, "anchor"), (2, "contacted"), (999, "catalog")])
def test_export_rejects_anchor_contacts_and_unknown_items(item, reason):
    queries, top, catalog, contacts = audit_inputs()
    invalid = top.with_columns(
        pl.when(pl.col("rank") == 1).then(item).otherwise(pl.col("item_id")).alias("item_id")
    )
    with pytest.raises(ValueError, match=reason):
        audit(queries, invalid, catalog, contacts)


def test_source_generation_persists_the_same_factors_used_for_native_als(tmp_path, monkeypatch):
    from recsys.benchmarks import retrieval

    events = pl.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "item_id": [10, 12, 11, 12],
            "event_type": ["view"] * 4,
            "event_time_offset_us": [-1000000] * 4,
            "microcat_id": [9] * 4,
            "region_id": [7] * 4,
            "location_id": [1] * 4,
        }
    )
    raw = tmp_path / "raw"
    raw.mkdir()
    events.write_parquet(raw / "history.parquet")
    queries = pl.DataFrame(
        {
            "request_id": ["a", "b"],
            "user_id": [1, 2],
            "anchor_item_id": [10, 11],
            "anchor_location_id": [1, 1],
            "microcat_id": [9, 9],
            "region_id": [7, 7],
            "cutoff_day": [0, 0],
        }
    )
    catalog = pl.DataFrame(
        {
            "item_id": [10, 11, 12, 13],
            "microcat_id": [9] * 4,
            "region_id": [7] * 4,
            "location_id": [1] * 4,
        }
    )
    data = SimpleNamespace(
        output=tmp_path / "sources",
        catalog=catalog,
        protocol=SimpleNamespace(data_dir=str(raw)),
        first_contacts=pl.DataFrame(
            schema={"user_id": pl.Int64, "item_id": pl.Int64, "first_contact_us": pl.Int64}
        ),
        selected=lambda day: (
            queries,
            pl.DataFrame(schema={"request_id": pl.String, "item_id": pl.Int64}),
            2,
        ),
        history=lambda day, users: events,
    )
    settings = replace(
        ClassicConfig.load(Path("configs/experiments/classic.toml")),
        output_dir=str(tmp_path / "cache/classic"),
        als_iterations=2,
        als_factors=4,
        threads=1,
    )
    monkeypatch.setattr(retrieval, "dataset_manifest", lambda config: {})
    captured = []

    def sink(market, q, fitted, items):
        users, ids, model = fitted
        captured.append(
            (
                market,
                q,
                users.copy(),
                ids.copy(),
                model.user_factors.copy(),
                model.item_factors.copy(),
                items,
            )
        )

    data.output.mkdir()
    retrieval.predict_day(data, settings, 0, ["implicit_als"], factor_sink=sink)
    assert len(captured) == 1
    _, q, users, items, uv, iv, candidates = captured[0]
    assert candidates == {10, 11, 12, 13}
    source = (
        pl.read_parquet(data.output / "0/implicit_als.parquet")
        .filter(pl.col("source") == "model")
        .join(q.select("request_id", "user_id"), on="request_id")
    )
    expected = [
        float(uv[np.searchsorted(users, u)] @ iv[np.searchsorted(items, i)])
        for u, i in source.select("user_id", "item_id").iter_rows()
    ]
    np.testing.assert_allclose(source["score"].to_numpy(), expected, atol=1e-6)


def test_full_export_from_raw_parquet_is_cached_audited_and_deterministic(
    tiny_profile, tmp_path, monkeypatch
):
    from recsys.benchmarks import retrieval
    from recsys.serving.run import export, freeze, prepare_features, sources

    profile_path, _, _ = tiny_profile
    raw = tmp_path / "dataset"
    raw.mkdir()
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "microcat_id": [9] * 4,
            "region_id": [7] * 4,
            "location_id": [1] * 4,
        }
    )
    catalog.write_parquet(raw / "catalog.parquet")
    requests = pl.DataFrame(
        {
            "request_id": ["first", "second"],
            "user_id": [5, 6],
            "anchor_item_id": [1, 3],
            "anchor_view_offset_us": [-1000000] * 2,
        }
    )
    requests.write_parquet(raw / "requests.parquet")
    pl.DataFrame(
        {
            "user_id": [5, 5, 6, 6],
            "item_id": [1, 2, 3, 4],
            "event_type": ["view", "first_text_message", "view", "favorite"],
            "event_time_offset_us": [-1000000] * 4,
            "microcat_id": [9] * 4,
            "region_id": [7] * 4,
            "location_id": [1] * 4,
        }
    ).write_parquet(raw / "history.parquet")
    root = tmp_path / "export"
    root.mkdir()
    args = SimpleNamespace(data_dir=raw, requests=raw / "requests.parquet", output_dir=root)
    profile = Profile(profile_path)
    monkeypatch.setattr(retrieval, "dataset_manifest", lambda config: {})
    freeze(args, profile)
    sources(args)
    prepare_features(args)
    matrix = root / "features/0000.parquet"
    timestamp = matrix.stat().st_mtime_ns
    prepare_features(args)
    assert matrix.stat().st_mtime_ns == timestamp
    export(args, profile)
    original = (root / "answer.csv").read_bytes()
    export(args, profile)
    assert (root / "answer.csv").read_bytes() == original
    report = json.loads((root / "audit.json").read_text())
    assert report["queries"] == 2
    assert report["violations"] == 0
    assert report["recommendations"] == 5
    assert report["deterministic_replay_verified"]
