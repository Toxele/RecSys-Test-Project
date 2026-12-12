from dataclasses import replace
from pathlib import Path

import polars as pl

from recsys.baseline_data import DAY_US, BaselineConfig
from recsys.replay.data import select_queries
from recsys.temporal import make_queries


def test_replay_preserves_latest_view_per_market_and_original_query_limit():
    protocol = replace(
        BaselineConfig.load(Path("configs/experiments/baseline.toml")),
        sample_modulo=1,
        max_queries=2,
    )
    catalog = pl.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "microcat_id": [7, 7, 8, 9],
            "region_id": [1] * 4,
            "location_id": [2] * 4,
        }
    )
    views = pl.DataFrame(
        {
            "user_id": [10] * 4,
            "item_id": [1, 2, 3, 4],
            "event_time_offset_us": [-DAY_US - 10, -DAY_US - 1, -DAY_US - 2, -DAY_US - 3],
        }
    )
    all_markets = make_queries(views, catalog, -1)
    selected = select_queries(all_markets, protocol, -1)
    assert selected.height == 2
    assert not selected.select("user_id", "microcat_id", "region_id").is_duplicated().any()
    assert 1 not in selected["anchor_item_id"]
    assert selected.equals(select_queries(all_markets.reverse(), protocol, -1))


def test_replay_keeps_the_same_user_hash_cohort():
    protocol = BaselineConfig.load(Path("configs/experiments/baseline.toml"))
    frame = pl.DataFrame(
        {
            "user_id": list(range(1000)),
            "anchor_item_id": list(range(1000)),
            "anchor_view_offset_us": [-DAY_US] * 1000,
        }
    )
    selected = select_queries(frame, protocol, -1)
    expected = frame.filter(pl.col("user_id").hash(seed=42) % 100 == 0)
    assert selected["user_id"].sort().equals(expected["user_id"].sort())


def test_computed_findings_become_markdown_without_changing_sections():
    import nbformat

    from recsys.replay.report import markdown_findings

    cell = nbformat.v4.new_code_cell("value = 1\ndisplay(Markdown('Measured result'))\n")
    cell.outputs = [
        nbformat.v4.new_output("display_data", data={"text/markdown": "Measured result"})
    ]
    notebook = nbformat.v4.new_notebook(
        cells=[cell, nbformat.v4.new_markdown_cell("## Выводы\n\nNext step")]
    )
    markdown_findings(notebook)
    assert len(notebook.cells) == 2
    assert notebook.cells[0].source.strip() == "value = 1"
    assert notebook.cells[0].outputs == []
    assert notebook.cells[1].source == "## Выводы\n\nMeasured result\n\nNext step"
