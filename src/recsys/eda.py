"""Shared storage and presentation helpers for exploratory notebooks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def weighted_ecdf(frame: pl.DataFrame, value: str, weight: str | None = None) -> pl.DataFrame:
    """Return the share of total weight at or below each distinct value."""
    data = frame.select(
        pl.col(value).cast(pl.Float64).alias("value"),
        (pl.col(weight).cast(pl.Float64) if weight else pl.lit(1.0)).alias("weight"),
    )
    if (
        data.is_empty()
        or data.select(pl.any_horizontal(pl.all().is_null() | ~pl.all().is_finite()).any()).item()
    ):
        raise ValueError("ECDF requires nonempty, finite values and weights")
    if data["weight"].min() < 0 or data["weight"].sum() <= 0:
        raise ValueError("ECDF weights must be nonnegative with positive total")
    return (
        data.filter(pl.col("weight") > 0)
        .group_by("value")
        .agg(pl.col("weight").sum())
        .sort("value")
        .with_columns((pl.col("weight").cum_sum() / pl.col("weight").sum()).alias("fraction"))
    )


class EdaStudy:
    def __init__(self, name: str, *, sample_modulo: int = 100, seed: int = 42) -> None:
        self.root = next(
            path
            for path in (Path.cwd(), *Path.cwd().parents)
            if (path / "pyproject.toml").exists() and (path / "src/recsys").exists()
        )
        self.name = name
        self.data_dir = self.root / "dataset/public_dataset"
        self.output_dir = self.root / "artifacts/eda" / name
        self.cache_dir = self.root / "artifacts/eda/cache"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.files = {
            name: self.data_dir / f"{name}.parquet"
            for name in ("catalog", "history", "requests", "requests_extra")
        }
        self.fingerprint = {
            name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for name, path in self.files.items()
        }
        self.settings = {
            "sample_modulo": sample_modulo,
            "seed": seed,
            "polars": pl.__version__,
            "cache_version": 1,
        }
        self.timings: list[dict[str, object]] = []
        self.artifacts: list[Path] = []
        fingerprint_path = self.cache_dir / "input_fingerprint.json"
        stored = (
            json.loads(fingerprint_path.read_text(encoding="utf-8"))
            if fingerprint_path.exists()
            else {}
        )
        if stored.get("stats") != self.fingerprint:
            from recsys.releases import sha256

            stored = {
                "stats": self.fingerprint,
                "content": {name: sha256(path) for name, path in self.files.items()},
            }
            fingerprint_path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
        self.content_fingerprint = stored["content"]

    def cached(self, name: str, query: pl.LazyFrame) -> pl.DataFrame:
        payload = json.dumps({"files": self.fingerprint, "settings": self.settings}, sort_keys=True)
        plan = query.explain(optimized=False)
        legacy_key = hashlib.sha256((payload + plan).encode()).hexdigest()[:16]
        portable_plan = plan.replace(str(self.root), "${PROJECT}").replace(
            self.root.as_posix(), "${PROJECT}"
        )
        portable_payload = json.dumps(
            {"files": self.content_fingerprint, "settings": self.settings}, sort_keys=True
        )
        key = hashlib.sha256((portable_payload + portable_plan).encode()).hexdigest()[:16]
        path = self.cache_dir / f"{name}-{key}.parquet"
        legacy = self.cache_dir / f"{name}-{legacy_key}.parquet"
        if not path.exists() and legacy.exists():
            from shutil import copyfile

            copyfile(legacy, path)
        start = perf_counter()
        hit = path.exists()
        if hit:
            result = pl.read_parquet(path)
        else:
            result = query.collect(engine="streaming")
            temporary = path.with_suffix(".tmp.parquet")
            result.write_parquet(temporary)
            temporary.replace(path)
        self.timings.append({"table": name, "seconds": perf_counter() - start, "cache": hit})
        return result

    def show(self, name: str, table: pl.DataFrame) -> None:
        from IPython.display import display

        path = self.output_dir / f"{name}.csv"
        table.write_csv(path)
        self.artifacts.append(path)
        display(table)

    @staticmethod
    def interpret(text: str) -> None:
        from IPython.display import Markdown, display

        display(Markdown(text))

    def save_plot(self, fig: Figure, name: str) -> None:
        import matplotlib.pyplot as plt
        from IPython.display import display

        fig.tight_layout()
        path = self.output_dir / f"{name}.png"
        fig.savefig(path, dpi=140, bbox_inches="tight")
        self.artifacts.append(path)
        display(fig)
        plt.close(fig)

    def finish(
        self, *, log_mlflow: bool = False, tracking_uri: str = "http://127.0.0.1:5001"
    ) -> None:
        manifest = {"study": self.name, "settings": self.settings, "files": self.fingerprint}
        (self.output_dir / "settings.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pl.DataFrame(self.timings).write_csv(self.output_dir / "execution_time.csv")
        if log_mlflow:
            from mlflow import MlflowClient

            client = MlflowClient(tracking_uri=tracking_uri)
            experiment = client.get_experiment_by_name("recsys-eda")
            experiment_id = (
                experiment.experiment_id if experiment else client.create_experiment("recsys-eda")
            )
            run = client.create_run(
                experiment_id, tags={"mlflow.runName": self.name, "stage": "eda"}
            )
            run_id = run.info.run_id
            try:
                client.log_dict(run_id, manifest, "settings.json")
                for path in sorted(set(self.artifacts)):
                    client.log_artifact(run_id, str(path))
                client.set_terminated(run_id, status="FINISHED")
            except Exception:
                client.set_terminated(run_id, status="FAILED")
                raise
