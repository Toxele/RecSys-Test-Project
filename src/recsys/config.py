import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    run_name: str
    data_dir: Path
    tracking_uri: str


def load_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as source:
        values = tomllib.load(source)
    expected = {"name", "run_name", "data_dir", "tracking_uri"}
    if set(values) != expected:
        raise ValueError(f"Config must contain exactly: {sorted(expected)}")
    if any(not isinstance(value, str) or not value.strip() for value in values.values()):
        raise ValueError("Config values must be non-empty strings")
    # Relative data paths are resolved from the invocation working directory.
    return ExperimentConfig(**{**values, "data_dir": Path(values["data_dir"]).resolve()})
