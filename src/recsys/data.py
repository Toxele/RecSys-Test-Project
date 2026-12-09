from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

REQUIRED_COLUMNS = {
    "catalog": {"item_id", "microcat_id", "location_id", "region_id"},
    "history": {
        "user_id",
        "item_id",
        "event_type",
        "event_time_offset_us",
        "microcat_id",
        "location_id",
        "region_id",
    },
    "requests": {"request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"},
    "requests_extra": {"request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"},
}


def inspect_dataset(data_dir: Path) -> dict[str, dict[str, object]]:
    """Check required columns and inspect footers without loading the event log."""
    summary = {}
    for name, required in REQUIRED_COLUMNS.items():
        path = data_dir / f"{name}.parquet"
        schema = pl.scan_parquet(path).collect_schema()
        missing = required - set(schema.names())
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        metadata = pq.read_metadata(path)
        summary[name] = {
            "rows": metadata.num_rows,
            "row_groups": metadata.num_row_groups,
            "bytes": path.stat().st_size,
            "schema": {column: str(dtype) for column, dtype in schema.items()},
        }
    return summary
