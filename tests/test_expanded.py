from types import SimpleNamespace

import polars as pl
import pytest

pytest.importorskip("numpy")
pytest.importorskip("lightgbm")
pytest.importorskip("catboost")

from recsys.benchmarks.retrieval import SCHEMA
from recsys.expanded.pools import coverage, merge_sources


def test_temporal_selector_folds_use_only_observable_labels():
    from recsys.expanded.cascade import temporal_folds

    days = list(range(-21, -4))
    folds = temporal_folds(days, 5, 4)
    assert [day for fold in folds for day in fold.predict_days] == list(range(-16, -4))
    assert len(folds) == 3
    for fold in folds:
        assert max(fold.train_days) + 1 <= min(fold.predict_days)
        assert not set(fold.train_days) & set(fold.predict_days)
    with pytest.raises(ValueError):
        temporal_folds([-3, -3, -1], 1, 1)


def test_selector_keeps_original_source_scores_and_can_select_a_deep_candidate():
    from recsys.expanded.cascade import selected_pool

    pool = source([10, 20]).with_columns(
        pl.Series("rank", [1, 320]), pl.Series("score", [0.03, 0.007])
    )
    chosen = pl.DataFrame({"request_id": ["q"], "item_id": [20], "rank": [1]})
    selected = selected_pool(pool, chosen)
    assert selected["item_id"].to_list() == [20]
    assert selected["rank"].item() == 1
    assert selected["score"].item() == 0.007
    with pytest.raises(ValueError, match="outside"):
        selected_pool(pool, chosen.with_columns(pl.lit(99).alias("item_id")))
    with pytest.raises(ValueError, match="Duplicate"):
        selected_pool(pool, pl.concat([chosen, chosen]))


def test_ranking_sampler_keeps_all_positive_rows_and_classifier_background():
    from recsys.expanded.models import sample_training

    frame = pl.DataFrame(
        {
            "request_id": ["positive"] * 6 + ["background"] * 4,
            "item_id": list(range(10)),
            "label": [1, 1, 0, 0, 0, 0] + [0] * 4,
            "retrieval_score": [1.0] * 10,
        }
    )
    sampled = sample_training(frame, 2, 42, selector=False)
    assert sampled.height == 4
    assert sampled["label"].sum() == 2
    assert sampled["request_id"].unique().to_list() == ["positive"]
    classifier = sample_training(
        frame, 2, 42, selector=True, background=pl.DataFrame({"request_id": ["background"]})
    )
    assert classifier.filter(pl.col("request_id") == "background").height == 2
    assert classifier["label"].sum() == 2
    repeat = sample_training(frame.reverse(), 2, 42, selector=False)
    assert repeat.equals(sampled)


def test_als_gate_requires_the_registered_gain_and_positive_user_interval():
    from recsys.expanded.audit import choose_family

    assert choose_family(0.03, 0.01, 0.02) == "als"
    assert choose_family(0.03, -0.01, 0.02) == "light"
    assert choose_family(0.019, 0.01, 0.02) == "light"


def test_control_evaluation_requires_a_frozen_validation_decision(tmp_path):
    from recsys.expanded.models import ModelSpec, evaluate

    with pytest.raises(ValueError, match="Freeze validation"):
        evaluate(SimpleNamespace(output=tmp_path), ModelSpec("m", "light", 100, [-5]), "test")


@pytest.mark.parametrize("selector", [False, True])
def test_lightgbm_roundtrip_excludes_labels_and_handles_unknown_categories(
    tmp_path, monkeypatch, selector
):
    import numpy as np
    from mlflow import MlflowClient

    from recsys.expanded import models
    from recsys.expanded.data import MODEL_COLUMNS

    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    tracking = MlflowClient(tracking_uri=uri)
    tracking.create_experiment("tiny", artifact_location=(tmp_path / "artifacts").as_uri())
    rows = 60
    values = {column: [0.0] * rows for column in MODEL_COLUMNS}
    values.update(
        {
            "microcat_id": ["1"] * rows,
            "region_id": ["2"] * rows,
            "request_id": [f"q_{i // 3:03d}" for i in range(rows)],
            "item_id": list(range(rows)),
            "label": [int(i % 3 == 0) for i in range(rows)],
            "retrieval_score": [0.03 if i % 3 == 0 else 0.01 for i in range(rows)],
            "pair_views": [float(i % 3 == 0) for i in range(rows)],
        }
    )
    frame = pl.DataFrame(values)
    data = SimpleNamespace(
        output=tmp_path,
        config=SimpleNamespace(
            name="tiny", tracking_uri=uri, iterations=5, learning_rate=0.08, seed=42, threads=2
        ),
        expanded=SimpleNamespace(selector_iterations=5, selector_leaves=7, negative_count=20),
    )
    spec = models.ModelSpec("tiny_model", "light", 500, [-5], selector=selector)
    monkeypatch.setattr(models, "training_data", lambda data, spec: (frame, [{"day": -5}]))
    model, metadata = models.fit(data, spec)
    expected = models.predict(model, frame, metadata, 2)
    changed = frame.with_columns(
        (1 - pl.col("label")).alias("label"), pl.lit("unknown").alias("microcat_id")
    )
    actual = models.predict(model, changed, metadata, 2)
    assert np.isfinite(actual).all()
    assert "label" not in metadata["columns"]
    flipped = frame.with_columns((1 - pl.col("label")).alias("label"))
    np.testing.assert_array_equal(expected, models.predict(model, flipped, metadata, 2))

    def no_retraining(*args):
        raise AssertionError("Saved checkpoint must be loaded")

    monkeypatch.setattr(models, "training_data", no_retraining)
    loaded, stored = models.fit(data, spec)
    np.testing.assert_allclose(expected, models.predict(loaded, frame, stored, 2))


def source(ids, flags=None):
    return pl.DataFrame(
        {
            "request_id": ["q"] * len(ids),
            "item_id": ids,
            "rank": list(range(1, len(ids) + 1)),
            "score": [1.0] * len(ids),
            "source": flags or ["model"] * len(ids),
        },
        schema=SCHEMA,
    )


def test_native_union_does_not_repeat_fallback_votes_and_marks_missing_als():
    pool = merge_sources(
        {
            "fixed": source([1, 2]),
            "popularity": source([2, 3]),
            "personalized": source([3, 4], ["model", "fallback"]),
            "covisitation": source([4, 5], ["fallback", "model"]),
        },
        offset=60,
    )
    assert set(pool["item_id"]) == {1, 2, 3, 5}
    assert pool.select("request_id", "item_id").is_duplicated().sum() == 0
    assert pool["source_implicit_als_rank"].to_list() == [101] * 4
    assert pool["source_implicit_als_native"].sum() == 0
    assert pool.filter(pl.col("item_id") == 3)["source_personalized_rank"].item() == 1


def test_pool_oracle_keeps_missing_targets_and_empty_retrieval_queries():
    targets = pl.DataFrame({"request_id": ["q", "q", "missing"], "item_id": [1, 5, 99]})
    metrics = coverage(targets, source([1, 2, 5]), 2)
    q = metrics.filter(pl.col("request_id") == "q").row(0, named=True)
    assert q["candidate_recall"] == 0.5
    assert q["oracle_ndcg_10"] == pytest.approx(1 / (1 + 1 / __import__("math").log2(3)))
    assert metrics.filter(pl.col("request_id") == "missing")["candidate_recall"].item() == 0


def test_resource_monitor_records_failure_without_hiding_exception(tmp_path):
    import json

    from recsys.expanded.resources import measure

    with pytest.raises(ValueError, match="training failed"), measure(tmp_path, "fit"):
        raise ValueError("training failed")
    record = json.loads((tmp_path / "resources.jsonl").read_text())
    assert record["status"] == "failed"
    assert record["peak_process_rss_bytes"] > 0


def test_expanded_archive_uses_relative_destinations_and_leaves_source_untouched(
    tmp_path, monkeypatch
):
    import json
    from dataclasses import replace

    from recsys.benchmarks.data import ResearchConfig
    from recsys.expanded.config import ExpandedConfig, freeze

    # Test the archive in an isolated minimal project, including source timestamps.
    monkeypatch.chdir(tmp_path)
    config = ExpandedConfig(
        "e", "base.toml", "out", [100, 300, 500], [100, 200, 300, 500], 20, 80, 15, 5, 4, 0.02, 5000
    )
    base = SimpleNamespace(output_dir="legacy")
    monkeypatch.setattr(ResearchConfig, "load", lambda path: base)
    (tmp_path / "legacy").mkdir()
    (tmp_path / "legacy/experiment_retrieval.json").write_text(
        json.dumps({"protocol": {"input_stats": {}, "config": {"data_dir": "raw"}}})
    )
    files = [
        "src/recsys/expanded/config.py",
        "src/recsys/expanded/pools.py",
        "src/recsys/baseline.py",
        "src/recsys/baseline_data.py",
        "src/recsys/reranking/data.py",
        "src/recsys/metrics.py",
        "src/recsys/temporal.py",
        "pyproject.toml",
        "uv.lock",
        "base.toml",
    ]
    for relative in files:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    original = tmp_path / "src/recsys/expanded/pools.py"
    timestamp = original.stat().st_mtime_ns
    freeze(config, "test", ["pools"])
    assert original.stat().st_mtime_ns == timestamp
    assert (tmp_path / "out/source/test/src/recsys/expanded/pools.py").read_text() == "fixture"
    assert json.loads((tmp_path / "out/contract_test.json").read_text())["config"]["name"] == "e"
    with pytest.raises(ValueError, match="changed"):
        freeze(replace(config, negative_count=50), "test", ["pools"])


def test_real_request_output_checks_catalog_anchor_and_contact_rules():
    from recsys.expanded.probe import verify_top10

    catalog = pl.DataFrame(
        {
            "item_id": list(range(11)),
            "microcat_id": [1] * 11,
            "region_id": [2] * 11,
            "location_id": [3] * 11,
        }
    )
    q = pl.DataFrame(
        {
            "request_id": ["q"],
            "user_id": [8],
            "anchor_item_id": [0],
            "microcat_id": [1],
            "region_id": [2],
        }
    )
    data = SimpleNamespace(
        catalog=catalog,
        selected=lambda day: (q, pl.DataFrame(), 1),
        first_contacts=pl.DataFrame({"user_id": [8], "item_id": [5], "first_contact_us": [1]}),
    )
    top = pl.DataFrame({"request_id": ["q"] * 10, "item_id": list(range(1, 11))})
    assert verify_top10(data, top) == {"queries": 1, "rows": 10}
    with pytest.raises(ValueError, match="Invalid anchor"):
        verify_top10(
            data,
            top.with_columns(
                pl.when(pl.col("item_id") == 10)
                .then(99)
                .otherwise(pl.col("item_id"))
                .alias("item_id")
            ),
        )
    data.first_contacts = data.first_contacts.with_columns(pl.lit(0).alias("first_contact_us"))
    with pytest.raises(ValueError, match="previously contacted"):
        verify_top10(data, top)


def test_report_templates_compile_and_resolve_output_path(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")
    pytest.importorskip("nbconvert")
    pytest.importorskip("matplotlib")
    from recsys.expanded import report

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    (tmp_path / "src/recsys").mkdir(parents=True)
    root = tmp_path / "out"
    root.mkdir()
    (root / "plan.json").write_text(json.dumps({"selected_family": "als"}))
    for kind in ["matched_500", "cascade_100"]:
        directory = root / "models" / f"als_{kind}"
        directory.mkdir(parents=True)
        for split, days in [("validation", [-4, -3]), ("test", [-2, -1])]:
            for day in days:
                pl.DataFrame(
                    {
                        "request_id": [f"{day}_q"],
                        "user_id": [8],
                        "relevant_items": [1],
                        "ndcg_10": [0.2 if kind == "matched_500" else 0.25],
                    }
                ).write_parquet(directory / f"{split}_{day}_metrics.parquet")
    captured = []

    class Client:
        def __init__(self, book, **kwargs):
            self.book = book

        def execute(self):
            for cell in self.book.cells:
                if cell.cell_type == "code":
                    compile(cell.source, "notebook-cell", "exec")
            first = next(c for c in self.book.cells if c.cell_type == "code")
            namespace = {}
            exec(compile(first.source, "setup-cell", "exec"), namespace)
            assert namespace["OUT"] == root
            assert namespace["FAMILY"] == "als"
            captured.append(self.book)

    class Exporter:
        def from_notebook_node(self, book):
            return "<html/>", {}

    monkeypatch.setattr(report, "freeze", lambda *args: None)
    monkeypatch.setattr(report, "NotebookClient", Client)
    monkeypatch.setattr(report, "HTMLExporter", Exporter)
    monkeypatch.setattr(
        report.ResearchConfig, "load", lambda path: SimpleNamespace(output_dir="legacy")
    )
    report.run(SimpleNamespace(output_dir=str(root), baseline_config="unused"))
    assert len(captured) == 2
    assert Path("notebooks/baselines/04_candidate_pool.ipynb").exists()
    assert Path("notebooks/experiments/03_expanded_ranking.ipynb").exists()


def test_reused_sources_reject_a_changed_temporal_configuration(tmp_path):
    import json

    from recsys.expanded.diagnostics import verify_input_configs

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "experiment_retrieval.json").write_text(
        json.dumps(
            {"protocol": {"config": {"anchor_hours": 6}}, "classic_config": {"als_factors": 32}}
        )
    )
    protocol = tmp_path / "temporal.toml"
    classic = tmp_path / "classic.toml"
    protocol.write_text("anchor_hours = 6\n")
    classic.write_text("als_factors = 32\n")
    data = SimpleNamespace(
        legacy=legacy,
        output=tmp_path / "out",
        config=SimpleNamespace(protocol_config=str(protocol), classic_config=str(classic)),
    )
    timestamp = protocol.stat().st_mtime_ns
    verify_input_configs(data)
    assert protocol.stat().st_mtime_ns == timestamp
    assert (data.output / "source/inputs/protocol.toml").read_text() == "anchor_hours = 6\n"
    protocol.write_text("anchor_hours = 3\n")
    with pytest.raises(ValueError, match="protocol configuration changed"):
        verify_input_configs(data)
