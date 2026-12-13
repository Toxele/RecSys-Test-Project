from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from recsys.benchmarks.data import ResearchConfig


@dataclass(frozen=True)
class ExpandedConfig:
    name: str
    baseline_config: str
    output_dir: str
    candidate_limits: list[int]
    retrieval_limits: list[int]
    negative_count: int
    selector_iterations: int
    selector_leaves: int
    selector_warmup_days: int
    selector_block_days: int
    als_min_incremental_recall: float
    probe_queries: int

    @classmethod
    def load(cls, path: Path) -> ExpandedConfig:
        with path.open("rb") as stream:
            config = cls(**tomllib.load(stream))
        if config.candidate_limits != [100, 300, 500] or config.retrieval_limits != [
            100,
            200,
            300,
            500,
        ]:
            raise ValueError("The registered experiment uses fixed candidate budgets")
        if min(config.negative_count, config.selector_warmup_days, config.selector_block_days) < 1:
            raise ValueError("Sampling and temporal folds must be positive")
        return config

    def research(self) -> ResearchConfig:
        return replace(
            ResearchConfig.load(Path(self.baseline_config)),
            name=self.name,
            output_dir=self.output_dir,
        )


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def freeze(config: ExpandedConfig, stage: str, modules: list[str]) -> None:
    root = Path(config.output_dir)
    baseline = ResearchConfig.load(Path(config.baseline_config))
    old_contract = json.loads(
        (Path(baseline.output_dir) / "experiment_retrieval.json").read_text(encoding="utf-8")
    )
    for name, stats in old_contract["protocol"]["input_stats"].items():
        raw = Path(old_contract["protocol"]["config"]["data_dir"]) / name
        if raw.stat().st_size != stats["bytes"] or raw.stat().st_mtime_ns != stats["mtime_ns"]:
            raise ValueError("Raw data differs from the frozen baseline")
    files = sorted(
        {
            Path("src/recsys/expanded/config.py"),
            *[Path(f"src/recsys/expanded/{module}.py") for module in modules],
            *Path("src/recsys/benchmarks").glob("*.py"),
            *Path("src/recsys/baselines").rglob("*.py"),
            Path("src/recsys/baseline.py"),
            Path("src/recsys/baseline_data.py"),
            Path("src/recsys/reranking/data.py"),
            Path("src/recsys/metrics.py"),
            Path("src/recsys/temporal.py"),
            Path("pyproject.toml"),
            Path("uv.lock"),
            Path(config.baseline_config),
        }
    )
    contract = {
        "config": asdict(config),
        "baseline": old_contract,
        "files": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    }
    path = root / f"contract_{stage}.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != contract:
        raise ValueError(f"Stage {stage} changed; use a new output directory")
    write_json(path, contract)
    for source in files:
        destination = root / "source" / stage / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
