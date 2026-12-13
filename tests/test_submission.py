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


def test_published_extra_csv_matches_frozen_reference():
    import csv
    import json

    from recsys.releases import sha256

    release = json.loads(Path("models/quality/release.json").read_text(encoding="utf-8"))
    reference = release["reference_extra"]
    path = Path(reference["file"])
    assert sha256(path) == reference["sha256"]
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        assert next(rows) == ["request_id", "item_ids"]
        assert sum(1 for _ in rows) == reference["requests"]


def test_submission_stages_do_not_train_ranker_or_require_research_inputs():
    module = submission_module()
    args = module.parser().parse_args(["--requests", "custom.parquet"])
    commands = module.commands(args)
    assert [c[3] for c in commands] == ["sources", "features", "export"]
    assert all(c[-2:] == ["--requests", "custom.parquet"] for c in commands)


def test_extra_mode_uses_independent_output_and_resumable_market_batches():
    module = submission_module()
    args = module.parser().parse_args(["--extra"])
    commands = module.commands(args)
    assert len(commands) == 1
    assert commands[0][:2] == ["-m", "recsys.serving.extra"]
    assert args.output == Path("answer_extra.csv")
    assert args.output_dir == Path("artifacts/submission-extra-v1")
    with pytest.raises(ValueError, match="own reference"):
        module.commands(module.parser().parse_args(["--extra", "--verify-reference"]))


def test_extra_market_batches_never_split_a_market_and_keep_all_requests():
    from recsys.serving.extra import market_batches

    q = pl.DataFrame(
        {
            "request_id": ["a", "b", "c", "d", "e"],
            "microcat_id": [1, 2, 1, 3, 3],
            "region_id": [1] * 5,
        }
    )
    batches = market_batches(q, 2)
    assert sorted(pl.concat(batches)["request_id"].to_list()) == sorted(q["request_id"].to_list())
    assert [b.height for b in batches] == [2, 1, 2]
    assert all(b["microcat_id"].n_unique() == 1 for b in batches)


def test_extra_merge_preserves_primary_answers_and_original_extended_order():
    from recsys.serving.extra import combine_answers, ranked_lists

    q = pl.DataFrame({"request_id": ["new", "primary", "empty"]})
    pieces = [
        pl.DataFrame(
            {"request_id": ["empty", "primary", "new"], "item_ids": ["", "20 10", "-3 40"]}
        )
    ]
    primary = pl.DataFrame({"request_id": ["primary"], "item_ids": ["10 20"]})
    merged, differences = combine_answers(q, pieces, primary)
    assert merged["request_id"].to_list() == ["new", "primary", "empty"]
    assert merged["item_ids"].to_list() == ["-3 40", "10 20", ""]
    assert differences == 1
    top = ranked_lists(merged)
    assert top["rank"].to_list() == [1, 2, 1, 2]
    assert top["item_id"].to_list() == [-3, 40, 10, 20]
    with pytest.raises(ValueError, match="Incomplete"):
        combine_answers(q, [pieces[0].head(1)], primary)


def test_extra_rejects_reused_request_ids_with_changed_context():
    from recsys.serving.extra import shared_requests

    q = pl.DataFrame(
        {
            "request_id": ["a"],
            "user_id": [1],
            "anchor_item_id": [10],
            "anchor_view_offset_us": [-10],
        }
    )
    shared_requests(q, q)
    with pytest.raises(ValueError, match="original request records"):
        shared_requests(q, q.with_columns(pl.lit(2).alias("user_id")))


def test_extra_resume_verifies_finished_part_without_retraining(tmp_path, monkeypatch):
    import json

    from recsys.releases import sha256
    from recsys.serving.extra import run_batch

    (tmp_path / "parts").mkdir()
    (tmp_path / "audits").mkdir()
    part = tmp_path / "parts/0000.csv"
    part.write_text("request_id,item_ids\na,10\n")
    (tmp_path / "audits/0000.json").write_text(
        json.dumps({"queries": 1, "answer_sha256": sha256(part), "violations": 0})
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("A completed part started model preparation")

    monkeypatch.setattr("recsys.serving.extra.subprocess.run", forbidden)
    assert run_batch(0, pl.DataFrame({"request_id": ["a"]}), tmp_path, tmp_path, [], 1) == 1
    part.write_text("changed")
    with pytest.raises(ValueError, match="Invalid completed batch"):
        run_batch(0, pl.DataFrame({"request_id": ["a"]}), tmp_path, tmp_path, [], 1)


def test_extra_cleanup_cannot_remove_paths_outside_its_scratch_directory(tmp_path):
    from recsys.serving.extra import remove_work

    protected = tmp_path / "protected"
    protected.mkdir()
    with pytest.raises(ValueError, match="escapes"):
        remove_work(tmp_path, protected)
    assert protected.exists()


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
