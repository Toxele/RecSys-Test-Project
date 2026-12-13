from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import Booster

from recsys.als_features.factors import FEATURES
from recsys.baseline_data import FEATURE_SETS
from recsys.integration.data import SOURCE_FEATURES
from recsys.releases import Release


class Profile:
    def __init__(self, path: Path) -> None:
        self.settings = tomllib.loads(path.read_text(encoding="utf-8"))
        self.path = path
        self.release = Release(Path(self.settings["release"]))
        self.release.verify()
        self.metadata = json.loads(self.release.file("metadata").read_text(encoding="utf-8"))
        self.model = Booster(model_file=str(self.release.file("model")))
        self.columns = self.metadata["columns"]
        if self.model.feature_name() != self.columns:
            raise ValueError("Model and metadata feature order differ")
        expected = [
            *FEATURE_SETS["no_week"],
            "retrieval_score",
            *SOURCE_FEATURES,
            "memory_strength",
        ]
        if self.settings["full_als_similarities"]:
            expected += FEATURES
        if self.columns != expected or self.settings["candidate_limit"] != 300:
            raise ValueError("Profile does not match the frozen quality feature contract")

    def score(self, data: pl.DataFrame, threads: int = 2) -> np.ndarray:
        if not set(self.columns).issubset(data.columns):
            raise ValueError("Missing model features")
        if data.select(pl.any_horizontal(pl.col(self.columns).is_null()).any()).item():
            raise ValueError("Null model features")
        categories = self.metadata["categories"]
        values = (
            data.select(
                [
                    pl.col(c).replace_strict(categories[c], default=-1)
                    if c in categories
                    else pl.col(c)
                    for c in self.columns
                ]
            )
            .to_numpy()
            .astype(np.float32)
        )
        if not np.isfinite(values).all():
            raise ValueError("Non-finite model features")
        scores = self.model.predict(values, num_threads=threads)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite model predictions")
        return scores
