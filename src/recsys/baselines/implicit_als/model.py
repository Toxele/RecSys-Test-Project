from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from implicit.cpu.als import AlternatingLeastSquares

from recsys.baselines.common import ClassicConfig


def fit_market(interactions: pl.DataFrame, day: int, config: ClassicConfig) -> tuple[Any, Any, Any]:
    from implicit.cpu.als import AlternatingLeastSquares

    pairs = (
        interactions.with_columns(
            (
                pl.col("strength").log1p()
                * (2.0 ** (-(day - pl.col("day")) / config.half_life_days))
            ).alias("confidence")
        )
        .group_by("user_id", "item_id")
        # Sum Float32 contributions in Float64 before the final CSR cast.
        # This keeps the interaction matrix invariant to grouped row order.
        .agg(pl.col("confidence").cast(pl.Float64).sum())
    )
    users, user_index = np.unique(pairs["user_id"].to_numpy(), return_inverse=True)
    items, item_index = np.unique(pairs["item_id"].to_numpy(), return_inverse=True)
    matrix = csr_matrix(
        (pairs["confidence"].to_numpy().astype(np.float32), (user_index, item_index)),
        shape=(len(users), len(items)),
        dtype=np.float32,
    )
    model = AlternatingLeastSquares(
        factors=config.als_factors,
        regularization=config.als_regularization,
        alpha=config.als_alpha,
        iterations=config.als_iterations,
        num_threads=config.threads,
        random_state=config.seed,
    )
    model.fit(matrix, show_progress=False)
    return users, items, model


def score_user(
    user: int, users: NDArray, items: NDArray, model: AlternatingLeastSquares, allowed_ids: NDArray
) -> tuple[Any, Any]:
    position = np.searchsorted(users, user)
    if position == len(users) or users[position] != user:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    columns = np.searchsorted(items, allowed_ids)
    valid = columns < len(items)
    valid[valid] &= items[columns[valid]] == allowed_ids[valid]
    columns, ids = columns[valid], allowed_ids[valid]
    # Previously viewed items remain eligible. Only contacts and anchor are excluded later.
    return ids, model.item_factors[columns] @ model.user_factors[position]
