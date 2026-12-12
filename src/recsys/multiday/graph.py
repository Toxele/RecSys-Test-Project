from __future__ import annotations

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from recsys.baseline_data import DAY_US
from recsys.baselines.common import ClassicConfig, top_indices


def windows(interactions: pl.DataFrame, width: int) -> pl.DataFrame:
    """Sliding calendar windows ending on each user's observed active day."""
    if width not in [1, 3, 7]:
        raise ValueError("Registered window widths are 1, 3 and 7")
    base = interactions.select("user_id", "item_id", "day", "last_us")
    if width == 1:
        return base
    ends = base.select("user_id", "day").unique()
    expanded = pl.concat(
        [base.with_columns((pl.col("day") + offset).alias("day")) for offset in range(width)]
    )
    return (
        expanded.join(ends, on=["user_id", "day"], how="semi")
        .group_by("user_id", "item_id", "day")
        .agg(pl.col("last_us").max())
    )


def fit(
    baskets: pl.DataFrame,
    candidate_ids: np.ndarray,
    seed_ids: np.ndarray,
    cfg: ClassicConfig,
    day: int,
    event_half_life: float | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if baskets["last_us"].max() > day * DAY_US:
        raise ValueError("Future event in sliding baskets")
    capped = (
        baskets.sort(
            ["user_id", "day", "last_us", "item_id"], descending=[False, False, True, False]
        )
        .with_columns(pl.col("item_id").cum_count().over("user_id", "day").alias("position"))
        .filter(pl.col("position") <= cfg.basket_cap)
    )
    users, ui = np.unique(capped["user_id"].to_numpy(), return_inverse=True)
    items, ii = np.unique(capped["item_id"].to_numpy(), return_inverse=True)
    dates = capped["day"].to_numpy().astype(np.int64)
    span = int(dates.max() - dates.min() + 1)
    codes, bi = np.unique(ui * span + dates - dates.min(), return_inverse=True)
    basket_users = codes // span
    sizes = np.bincount(bi)
    user_baskets = np.bincount(basket_users, minlength=len(users))
    basket_days = codes % span + dates.min()
    decay = 2.0 ** (-(day - basket_days) / cfg.half_life_days)
    weights = np.sqrt(decay / (sizes * user_baskets[basket_users])).astype(np.float32)
    values = weights[bi]
    if event_half_life is not None:
        if event_half_life <= 0:
            raise ValueError("Event half-life must be positive")
        right_edge = np.minimum((dates + 1) * DAY_US, day * DAY_US)
        age_days = np.maximum(right_edge - capped["last_us"].to_numpy(), 0) / DAY_US
        values = values * np.exp2(-age_days / event_half_life).astype(np.float32)
    matrix = csr_matrix((values, (bi, ii)), shape=(len(codes), len(items)), dtype=np.float32)
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel())
    ci = np.searchsorted(items, candidate_ids)
    valid = ci < len(items)
    valid[valid] &= items[ci[valid]] == candidate_ids[valid]
    ci, candidate_ids = ci[valid], candidate_ids[valid]
    si = np.searchsorted(items, seed_ids)
    valid = si < len(items)
    valid[valid] &= items[si[valid]] == seed_ids[valid]
    si, seed_ids = si[valid], seed_ids[valid]
    right = matrix[:, ci]
    output = {}
    for start in range(0, len(seed_ids), cfg.seed_batch):
        columns = si[start : start + cfg.seed_batch]
        similarities = (matrix[:, columns].T @ right).tocsr()
        for offset, column in enumerate(columns):
            row = similarities.getrow(offset)
            ids = candidate_ids[row.indices]
            scores = row.data / (norms[column] * norms[ci[row.indices]] + cfg.similarity_shrinkage)
            selected = top_indices(ids, scores, cfg.neighbor_limit, {int(items[column])})
            output[int(items[column])] = (ids[selected], scores[selected])
    return output
