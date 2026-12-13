from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from recsys.als_features.factors import frame, subset
from recsys.benchmarks.data import Data, ResearchConfig
from recsys.expanded.config import write_json
from recsys.temporal import TemporalConfig


class ExportData(Data):
    def __init__(self, data_dir: Path, requests: Path, root: Path) -> None:
        self.config = replace(
            ResearchConfig.load(Path("configs/experiments/research.toml")),
            output_dir=str(root / "sources"),
        )
        self.protocol = replace(
            TemporalConfig.load(Path(self.config.protocol_config)), data_dir=str(data_dir)
        )
        self.raw = data_dir
        self.output = root / "sources"
        self.output.mkdir(exist_ok=True, parents=True)
        context = root / "context"
        context.mkdir(exist_ok=True)
        self.catalog = pl.read_parquet(data_dir / "catalog.parquet")
        original = pl.read_parquet(requests)
        if original["request_id"].n_unique() != original.height:
            raise ValueError("Duplicate input request IDs")
        self.queries = original.join(
            self.catalog.rename({"item_id": "anchor_item_id", "location_id": "anchor_location_id"}),
            on="anchor_item_id",
            how="left",
            maintain_order="left",
            validate="m:1",
        ).with_columns(pl.lit(0).cast(pl.Int16).alias("cutoff_day"))
        if self.queries["microcat_id"].null_count() or self.queries["region_id"].null_count():
            raise ValueError("Request anchor or market absent from catalog")
        self.markets = (
            self.queries.select("microcat_id", "region_id")
            .unique()
            .sort("microcat_id", "region_id")
            .with_row_index("market_id")
        )
        self.queries.write_parquet(context / "queries.parquet")
        contacts = context / "contacts.parquet"
        if not contacts.exists():
            raw = (
                pl.scan_parquet(data_dir / "history.parquet")
                .filter(
                    (pl.col("event_type") == "first_text_message")
                    & (pl.col("event_time_offset_us") <= 0)
                )
                .join(original.select("user_id").unique().lazy(), on="user_id", how="semi")
                .group_by("user_id", "item_id")
                .agg(pl.col("event_time_offset_us").min().alias("first_contact_us"))
                .collect(engine="streaming")
            )
            raw.write_parquet(contacts)
        self.first_contacts = pl.read_parquet(contacts)
        self.events_path = context / "history.parquet"
        if not self.events_path.exists():
            super().history(0, original.select("user_id")).write_parquet(self.events_path)

    def selected(
        self, day: int, *, all_queries: bool = False
    ) -> tuple[pl.DataFrame, pl.DataFrame, int]:
        del all_queries
        if day != 0:
            raise ValueError("Export uses the common cutoff zero")
        targets = pl.DataFrame(
            schema={"request_id": pl.String, "item_id": self.catalog.schema["item_id"]}
        )
        return self.queries, targets, self.queries.height

    def history(self, day: int, users: pl.DataFrame) -> pl.DataFrame:
        if day != 0:
            raise ValueError("Wrong export cutoff")
        return pl.read_parquet(self.events_path).join(users.unique(), on="user_id", how="semi")


class FactorCapture:
    def __init__(self, root: Path, data: ExportData, memory: pl.DataFrame) -> None:
        self.root, self.data = root, data
        self.extra: dict[int, set[int]] = {}
        pieces = [memory.select("request_id", "item_id")]
        for path in data.output.glob("0/*.complete.json"):
            source = path.with_name(path.name.removesuffix(".complete.json") + ".parquet")
            if source.exists() and source.stem in [
                "fixed",
                "popularity",
                "covisitation",
                "personalized",
                "implicit_als",
            ]:
                pieces.append(pl.read_parquet(source, columns=["request_id", "item_id"]))
        values = (
            pl.concat(pieces, how="vertical_relaxed")
            .join(
                data.queries.select("request_id", "microcat_id", "region_id"),
                on="request_id",
            )
            .join(data.markets, on=["microcat_id", "region_id"])
        )
        for row in (
            values.group_by("market_id").agg(pl.col("item_id").unique()).iter_rows(named=True)
        ):
            self.extra[row["market_id"]] = set(row["item_id"])

    def __call__(
        self, market: int, queries: pl.DataFrame, fitted: tuple, candidates: set[int]
    ) -> None:
        ids = candidates | self.extra.get(market, set()) | set(queries["anchor_item_id"].to_list())
        users, items, model = fitted
        wanted_users, user_factors = subset(
            users, model.user_factors, queries["user_id"].to_numpy()
        )
        wanted_items, item_factors = subset(
            items, model.item_factors, np.asarray(sorted(ids), dtype=np.int64)
        )
        folder = self.root / str(market)
        folder.mkdir(exist_ok=True, parents=True)
        for name, result in [
            ("users", frame(market, wanted_users, user_factors, "user")),
            ("items", frame(market, wanted_items, item_factors, "item")),
        ]:
            temporary = folder / f"{name}.tmp.parquet"
            result.write_parquet(temporary)
            temporary.replace(folder / f"{name}.parquet")
        write_json(
            folder / "complete.json",
            {"market": market, "vectors": len(wanted_items), "cutoff_us": 0},
        )

    def finish(self, dimensions: int) -> None:
        self.root.mkdir(exist_ok=True, parents=True)
        for name, identifier in [("users", "user_id"), ("items", "item_id")]:
            paths = sorted(self.root.glob(f"*/{name}.parquet"))
            if paths:
                values = pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")
            else:
                values = pl.DataFrame(
                    schema={
                        "market_id": pl.UInt32,
                        identifier: pl.Int64,
                        "factor": pl.Array(pl.Float32, dimensions),
                    }
                )
            values.write_parquet(self.root / f"{name}.parquet")
        self.data.markets.write_parquet(self.root / "markets.parquet")
        write_json(self.root / "complete.json", {"cutoff_us": 0, "dimensions": dimensions})
