import importlib.util
from pathlib import Path

import polars as pl
import pytest

from recsys.serving.evaluation import ranking_metrics, summary


def submission_module():
    spec = importlib.util.spec_from_file_location("make_answer", Path("scripts/make_answer.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_submission_bundle_matches_profile_and_saved_validation():
    import json
    import tomllib

    module = submission_module()
    root = Path("models/quality")
    release = json.loads((root / "release.json").read_text(encoding="utf-8"))
    profile = tomllib.loads(Path("configs/profiles/quality.toml").read_text(encoding="utf-8"))
    for name, checksum in release["files"].items():
        assert module.digest(root / name) == checksum
    assert profile["release"] == "models/quality/release.json"
    assert not any("sha256" in name or "validation" in name for name in profile)
    validation = json.loads((root / "validation.json").read_text(encoding="utf-8"))
    assert validation["ranking"]["ndcg_10_positive"] > 0


def test_submission_stages_do_not_train_ranker_or_require_research_inputs():
    module = submission_module()
    args = module.parser().parse_args(["--requests", "custom.parquet"])
    commands = module.commands(args)
    assert [c[3] for c in commands] == ["sources", "features", "export"]
    assert all(c[-2:] == ["--requests", "custom.parquet"] for c in commands)


def test_submission_rejects_reference_mismatch_and_preserves_existing_output(tmp_path):
    module = submission_module()
    source, output = tmp_path / "source.csv", tmp_path / "answer.csv"
    source.write_text("request_id,item_ids\nq,1\n")
    with pytest.raises(ValueError, match="reference"):
        module.publish_answer(source, output, "incorrect")
    assert not output.exists()
    expected = module.digest(source)
    assert module.publish_answer(source, output, expected) == expected
    assert module.publish_answer(source, output, expected) == expected
    output.write_text("another result")
    with pytest.raises(FileExistsError):
        module.publish_answer(source, output, None)
    assert output.read_text() == "another result"


def test_recall_cutoffs_keep_targets_outside_candidates_and_average_queries():
    q = pl.DataFrame({"request_id": ["a", "b", "c"], "user_id": [1, 2, 3]})
    t = pl.DataFrame({"request_id": ["a", "a", "b"], "item_id": [10, 20, 30]})
    ranked = pl.DataFrame({"request_id": ["a", "b"], "item_id": [10, 30], "rank": [1, 11]})
    result = summary(ranking_metrics(q, t, ranked))
    assert result["recall_10_positive"] == 0.25
    assert result["recall_100_positive"] == 0.75
    assert result["queries"] == 3
    assert result["queries_with_targets"] == 2
    assert result["target_pairs"] == 3
    assert result["recall_10_all_queries"] == pytest.approx(1 / 6)
