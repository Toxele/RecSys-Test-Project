import json

import polars as pl


def test_rerank_report_handles_reference_schema_and_executes_from_tables(tmp_path, monkeypatch):
    from recsys.multiday import rerank_report

    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname="report-test"\nversion="0.0.0"')
    (tmp_path / "notebooks/experiments").mkdir(parents=True)
    cfg = {
        "output_dir": "artifacts/mock",
        "reference_dir": "reference",
        "train_days": [-6],
        "validation_days": [-4],
        "seed": 42,
    }
    monkeypatch.setattr(rerank_report, "config", lambda: cfg)
    root = tmp_path / cfg["output_dir"]
    for name in rerank_report.CASES:
        split = name.split("_")[0]
        directory = root / "models" / name
        directory.mkdir(parents=True)
        value = 0.1 if name.endswith("baseline") else 0.12 if name.endswith("control") else 0.13
        result = {
            "name": name,
            "split": split,
            "ndcg_10_positive": value,
            "delta_ndcg_10": value - 0.1,
            "ci_low": value - 0.11,
            "ci_high": value - 0.09,
            "queries": 1.0,
            "queries_with_targets": 1.0,
            "ndcg_10": value,
            "recall_100": 0.5,
            "recall_100_positive": 0.5,
            "fit_seconds": 1.0,
        }
        (directory / "result.json").write_text(json.dumps(result))
        pl.DataFrame(
            {"request_id": ["q"], "user_id": [1], "relevant_items": [1], "ndcg_10": [value]}
        ).write_parquet(directory / "validation_metrics.parquet")
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "result.json").write_text(
        json.dumps(
            {
                "name": "full_similarities",
                "ndcg_10_positive": 0.1,
                "queries": 1.0,
                "queries_with_targets": 1.0,
                "ndcg_10": 0.1,
                "recall_100": 0.5,
                "recall_100_positive": 0.5,
                "candidate_recall": 0.5,
                "oracle": 0.6,
                "fit_seconds": 1.0,
            }
        )
    )
    pl.DataFrame(
        {"request_id": ["q"], "user_id": [1], "relevant_items": [1], "ndcg_10": [0.1]}
    ).write_parquet(reference / "validation_metrics.parquet")
    for day in [-6, -4]:
        directory = root / "factors" / str(day)
        directory.mkdir(parents=True)
        (directory / "features.complete.json").write_text(
            json.dumps({"rows": 10, "dot_coverage": 1.0, "cosine_coverage": 1.0})
        )
    rerank_report.run()
    table = pl.read_csv(root / "model_comparison.csv")
    assert table.height == 7
    assert table.filter(pl.col("name") == "validation_baseline")["split"].item() == "validation"
    assert (root / "report.complete.json").exists()
