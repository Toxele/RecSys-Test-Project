from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray


class Popularity:
    """Local and regional popularity fused by reciprocal ranks."""

    def __init__(self, catalog: pl.DataFrame, interactions: pl.DataFrame, day: int) -> None:
        counts = (
            interactions.filter(pl.col("day") >= day - 7)
            .group_by("item_id")
            .agg(pl.col("strength").sum().alias("popularity"))
        )
        frame = (
            catalog.join(counts, on="item_id", how="left")
            .with_columns(pl.col("popularity").fill_null(0))
            .sort("item_id")
        )
        self.item_ids = frame["item_id"].to_numpy()
        self.locations = frame["location_id"].to_numpy()
        values = frame["popularity"].to_numpy()
        order = np.lexsort((self.item_ids, -values))
        self.regional = np.zeros(len(values), dtype=np.float32)
        warm_order = order[values[order] > 0]
        self.regional[warm_order] = 1 / (60 + np.arange(1, len(warm_order) + 1))
        self.local: dict[int, tuple[Any, Any]] = {}
        for location in np.unique(self.locations):
            indices = warm_order[self.locations[warm_order] == location]
            self.local[int(location)] = (indices, 1 / (60 + np.arange(1, len(indices) + 1)))

    def scores(self, location: int) -> NDArray:
        result = 0.3 * self.regional
        indices, values = self.local.get(location, ([], []))
        result[indices] += values
        return result
