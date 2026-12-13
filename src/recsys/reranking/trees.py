from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from lightgbm import LGBMRanker

from recsys.baseline_data import CAT_FEATURES, FEATURE_SETS, BaselineConfig
from recsys.reranking.data import RerankConfig, group_sizes, informative


def cat_pool(frame: pl.DataFrame, config: RerankConfig, *, grouped: bool = False) -> Pool:
    columns = FEATURE_SETS[config.feature_set]
    return Pool(
        frame.select(columns).to_numpy(),
        label=frame["label"].to_numpy(),
        cat_features=[column for column in CAT_FEATURES if column in columns],
        feature_names=columns,
        group_id=frame["request_id"].to_numpy() if grouped else None,
    )


class TreeRanker:
    def __init__(self, name: str, config: RerankConfig, protocol: BaselineConfig) -> None:
        self.name, self.config, self.protocol = name, config, protocol
        self.categories: dict[str, dict[str, int]] = {}
        self.model: Any = None

    def lightgbm_values(self, frame: pl.DataFrame) -> np.ndarray:
        columns = FEATURE_SETS[self.config.feature_set]
        return (
            frame.select(
                [
                    pl.col(column).replace_strict(self.categories[column], default=-1)
                    if column in self.categories
                    else pl.col(column)
                    for column in columns
                ]
            )
            .to_numpy()
            .astype(np.float32)
        )

    def fit(self, train: pl.DataFrame, directory: Path, prepared_key: str) -> dict[str, Any]:
        protocol = self.protocol
        if self.name in ("catboost_classifier", "catboost_ranker"):
            kind = "classifier" if self.name == "catboost_classifier" else "ranker"
            existing = Path(protocol.output_dir) / f"{kind}_{self.config.feature_set}" / "model.cbm"
            contract_path = Path(protocol.output_dir) / "experiment.json"
            previous = json.loads(contract_path.read_text()) if contract_path.exists() else {}
            if (
                existing.exists()
                and previous.get("config") == asdict(protocol)
                and previous.get("prepared_key") == prepared_key
            ):
                self.model = CatBoostClassifier() if kind == "classifier" else CatBoostRanker()
                self.model.load_model(str(existing))
                shutil.copy2(existing, directory / "model.cbm")
                return {"reused_model": True, "origin": str(existing)}
        if self.name != "catboost_classifier":
            train = informative(train)
        if self.name == "lightgbm_ranker":
            columns = FEATURE_SETS[self.config.feature_set]
            for column in CAT_FEATURES:
                if column in columns:
                    self.categories[column] = {
                        value: index for index, value in enumerate(sorted(train[column].unique()))
                    }
            self.model = LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                n_estimators=protocol.iterations,
                learning_rate=protocol.learning_rate,
                num_leaves=31,
                min_child_samples=20,
                reg_lambda=1.0,
                random_state=self.config.seed,
                n_jobs=self.config.threads,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
                lambdarank_truncation_level=10,
            )
            self.model.fit(
                self.lightgbm_values(train),
                train["label"].to_numpy(),
                group=group_sizes(train),
                categorical_feature=[columns.index(column) for column in self.categories],
            )
            self.model.booster_.save_model(str(directory / "model.txt"))
        else:
            parameters = {
                "iterations": protocol.iterations,
                "depth": protocol.depth,
                "learning_rate": protocol.learning_rate,
                "random_seed": self.config.seed,
                "thread_count": self.config.threads,
                "verbose": False,
                "allow_writing_files": False,
            }
            grouped = self.name == "catboost_ranker"
            self.model = (
                CatBoostRanker(loss_function="YetiRank:mode=NDCG;top=10", **parameters)
                if grouped
                else CatBoostClassifier(loss_function="Logloss", **parameters)
            )
            self.model.fit(cat_pool(train, self.config, grouped=grouped))
            self.model.save_model(str(directory / "model.cbm"))
        return {"train_groups": train["request_id"].n_unique(), "train_rows": train.height}

    def predict(self, frame: pl.DataFrame) -> np.ndarray:
        if self.name == "lightgbm_ranker":
            return self.model.predict(self.lightgbm_values(frame))
        pool = cat_pool(frame, self.config)
        if self.name == "catboost_classifier":
            return self.model.predict(pool, prediction_type="RawFormulaVal")
        return self.model.predict(pool)
