from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from recsys.baselines.common import ClassicConfig, top_indices


def fit_neighbors(
    interactions: pl.DataFrame,
    candidate_ids: NDArray,
    seeds: NDArray,
    config: ClassicConfig,
    day: int,
) -> dict[int, tuple[Any, Any]]:
    """Weighted cosine between seed items and eligible candidate items."""
    capped = (
        interactions.sort(
            ["user_id", "day", "last_us", "item_id"], descending=[False, False, True, False]
        )
        .with_columns(pl.col("item_id").cum_count().over("user_id", "day").alias("position"))
        .filter(pl.col("position") <= config.basket_cap)
    )
    users, user_index = np.unique(capped["user_id"].to_numpy(), return_inverse=True)
    items, item_index = np.unique(capped["item_id"].to_numpy(), return_inverse=True)
    dates = capped["day"].to_numpy().astype(np.int64)
    span = int(dates.max() - dates.min() + 1)
    basket_codes, basket_index = np.unique(
        user_index * span + dates - dates.min(), return_inverse=True
    )
    basket_users = basket_codes // span
    basket_sizes = np.bincount(basket_index)
    user_baskets = np.bincount(basket_users, minlength=len(users))
    basket_days = basket_codes % span + dates.min()
    decay = 2.0 ** (-(day - basket_days) / config.half_life_days)
    weights = np.sqrt(decay / (basket_sizes * user_baskets[basket_users])).astype(np.float32)
    matrix = csr_matrix(
        (weights[basket_index], (basket_index, item_index)),
        shape=(len(basket_codes), len(items)),
        dtype=np.float32,
    )
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel())
    candidate_columns = np.searchsorted(items, candidate_ids)
    valid = candidate_columns < len(items)
    valid[valid] &= items[candidate_columns[valid]] == candidate_ids[valid]
    candidate_columns = candidate_columns[valid]
    candidate_ids = candidate_ids[valid]
    seed_columns = np.searchsorted(items, seeds)
    valid = seed_columns < len(items)
    valid[valid] &= items[seed_columns[valid]] == seeds[valid]
    seed_columns, seeds = seed_columns[valid], seeds[valid]
    right = matrix[:, candidate_columns]
    output = {}
    for start in range(0, len(seeds), config.seed_batch):
        columns = seed_columns[start : start + config.seed_batch]
        similarities = (matrix[:, columns].T @ right).tocsr()
        for offset, column in enumerate(columns):
            row = similarities.getrow(offset)
            ids = candidate_ids[row.indices]
            values = row.data / (
                norms[column] * norms[candidate_columns[row.indices]] + config.similarity_shrinkage
            )
            chosen = top_indices(ids, values, config.neighbor_limit, {int(items[column])})
            output[int(items[column])] = (ids[chosen], values[chosen])
    return output


def score_seeds(
    seeds: list[tuple[int, float]], graph: dict[int, tuple[Any, Any]]
) -> tuple[Any, Any]:
    ids, values = [], []
    for item, weight in seeds:
        neighbors = graph.get(item)
        if neighbors is not None and len(neighbors[0]):
            ids.append(neighbors[0])
            values.append(neighbors[1] * weight)
    if not ids:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    ids = np.concatenate(ids)
    values = np.concatenate(values)
    unique, inverse = np.unique(ids, return_inverse=True)
    return unique, np.bincount(inverse, weights=values)
