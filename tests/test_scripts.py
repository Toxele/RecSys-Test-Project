import importlib.util
from pathlib import Path

import pytest


def runner():
    specification = importlib.util.spec_from_file_location(
        "project_runner", Path("scripts/project.py")
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_prepare_all_does_not_schedule_training():
    module = runner()
    args = module.parser().parse_args(["--prepare", "all", "--dry-run"])
    steps = module.plan(args)
    assert len(steps) == 3
    commands = [command for _, command in steps]
    assert commands[0][1] == "recsys.temporal"
    assert not any(
        "recsys.baseline" in command or "recsys.reranking.run" in command for command in commands
    )


def test_only_requires_a_notebook_run():
    module = runner()
    with pytest.raises(ValueError, match="requires"):
        module.plan(module.parser().parse_args(["--only", "experiments/01_baseline_comparison"]))


def test_export_schedules_the_frozen_pipeline_without_ranker_training():
    module = runner()
    steps = module.plan(module.parser().parse_args(["--export"]))
    assert steps == [
        ("Export and audit recommendations", ["scripts/make_answer.py", "--verify-reference"])
    ]


def test_dry_run_never_executes_a_subprocess(monkeypatch):
    module = runner()
    monkeypatch.setattr(
        module.sys, "argv", ["project.py", "--prepare", "all", "--train", "baseline", "--dry-run"]
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Dry run executed a command")

    monkeypatch.setattr(module.subprocess, "run", forbidden)
    module.main()
