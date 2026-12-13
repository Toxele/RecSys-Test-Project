from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from recsys.baseline_data import DAY_US
from recsys.benchmarks.data import ResearchConfig
from recsys.temporal import TemporalConfig


def total_variation(a: pl.DataFrame, b: pl.DataFrame, keys: list[str]) -> float:
    left = a.group_by(keys).len().with_columns((pl.col("len") / a.height).alias("p")).drop("len")
    right = b.group_by(keys).len().with_columns((pl.col("len") / b.height).alias("q")).drop("len")
    return float(
        left.join(right, on=keys, how="full", coalesce=True)
        .select((pl.col("p").fill_null(0) - pl.col("q").fill_null(0)).abs().sum() / 2)
        .item()
    )


def run(config: ResearchConfig) -> None:
    protocol = TemporalConfig.load(Path(config.protocol_config))
    output = Path(config.output_dir) / "audit"
    output.mkdir(parents=True, exist_ok=True)
    catalog = pl.scan_parquet(Path(protocol.data_dir) / "catalog.parquet")
    datasets = {}
    for name in ("requests", "requests_extra"):
        frame = pl.read_parquet(Path(protocol.data_dir) / f"{name}.parquet")
        datasets[name] = (
            catalog.rename({"item_id": "anchor_item_id"})
            .join(frame.lazy(), on="anchor_item_id", how="inner")
            .collect(engine="streaming")
        )
    real, extra = datasets["requests"], datasets["requests_extra"]
    selected_users = real.select("user_id").unique()
    cohort = extra.join(selected_users, on="user_id", how="semi")
    pool_users = np.sort(extra["user_id"].unique().to_numpy())
    rng = np.random.default_rng(config.seed)
    random_distances = []
    for repeat in range(100):
        user_ids = rng.choice(pool_users, size=selected_users.height, replace=False)
        sample = extra.filter(pl.col("user_id").is_in(pl.Series(user_ids).implode()))
        random_distances.append(
            {
                "repeat": repeat,
                "market_tv": total_variation(sample, extra, ["microcat_id", "region_id"]),
                "region_tv": total_variation(sample, extra, ["region_id"]),
                "queries_per_user": sample.height / selected_users.height,
            }
        )
    random_frame = pl.DataFrame(random_distances)
    random_frame.write_csv(output / "random_user_cohorts.csv")
    observed = {
        "requests": real.height,
        "users": selected_users.height,
        "cohort_has_all_requests_for_selected_users": cohort.height == real.height
        and cohort.join(real.select("request_id"), on="request_id", how="anti").is_empty(),
        "market_tv": total_variation(real, extra, ["microcat_id", "region_id"]),
        "region_tv": total_variation(real, extra, ["region_id"]),
        "queries_per_user": real.height / selected_users.height,
    }
    for metric in ("market_tv", "region_tv", "queries_per_user"):
        observed[f"{metric}_random_95_low"] = random_frame[metric].quantile(0.025)
        observed[f"{metric}_random_95_high"] = random_frame[metric].quantile(0.975)
    (output / "cohort_comparison.json").write_text(json.dumps(observed, indent=2), encoding="utf-8")
    print(json.dumps(observed), flush=True)
    summaries, markets = [], []
    for day, role in [(0, "requests"), (0, "requests_extra"), *protocol.schedule()]:
        if role in datasets:
            queries = datasets[role]
        else:
            queries = pl.read_parquet(Path(protocol.output_dir) / str(day) / "queries.parquet")
        ages = (day * DAY_US - queries["anchor_view_offset_us"]) / (DAY_US / 24)
        per_user = queries.group_by("user_id").len()["len"]
        record = {
            "day": day,
            "split": role,
            "queries": queries.height,
            "users": queries["user_id"].n_unique(),
            "queries_per_user": queries.height / queries["user_id"].n_unique(),
            "queries_per_user_p90": per_user.quantile(0.9),
            "queries_per_user_max": per_user.max(),
            "anchor_age_hours_p50": ages.median(),
            "anchor_age_hours_p90": ages.quantile(0.9),
            "market_tv_vs_extra": total_variation(queries, extra, ["microcat_id", "region_id"]),
        }
        summaries.append(record)
        markets.append(
            queries.group_by("microcat_id", "region_id")
            .len()
            .with_columns(pl.lit(day).alias("day"), pl.lit(role).alias("split"))
        )
    pl.DataFrame(summaries).write_csv(output / "query_distributions.csv")
    pl.concat(markets).write_parquet(output / "market_distributions.parquet")
    # All aggregates below end at zero, the inference cutoff of the supplied requests.
    activities = (
        pl.scan_parquet(Path(protocol.data_dir) / "history.parquet")
        .filter(
            (pl.col("event_time_offset_us") > -7 * DAY_US) & (pl.col("event_time_offset_us") <= 0)
        )
        .join(extra.select("user_id").unique().lazy(), on="user_id", how="semi")
        .group_by("user_id")
        .agg(
            pl.len().alias("events_7d"),
            (pl.col("event_type") == "first_text_message").sum().alias("messages_7d"),
            pl.col("event_time_offset_us").max().alias("last_us"),
        )
        .collect(engine="streaming")
    )
    activity_rows = []
    for name, frame in datasets.items():
        users = frame.select("user_id").unique().join(activities, on="user_id", how="left")
        activity_rows.append(
            {
                "dataset": name,
                "users": users.height,
                "events_7d_p50": users["events_7d"].median(),
                "events_7d_p90": users["events_7d"].quantile(0.9),
                "message_user_share_7d": (users["messages_7d"] > 0).mean(),
            }
        )
    pl.DataFrame(activity_rows).write_csv(output / "user_activity.csv")


if __name__ == "__main__":
    run(ResearchConfig.load(Path("configs/experiments/research.toml")))
