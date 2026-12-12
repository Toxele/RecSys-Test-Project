import ast

import polars as pl
import pytest

pytest.importorskip("numpy")
pytest.importorskip("lightgbm")

from recsys.baseline_data import DAY_US
from recsys.integration.data import combine, memory_source


def test_memory_uses_current_catalog_market_and_excludes_contacts_and_anchor():
    events = pl.DataFrame(
        {
            "user_id": [1] * 5,
            "item_id": [10, 20, 30, 40, 50],
            "event_type": ["view", "view", "view", "first_text_message", "view"],
            "event_time_offset_us": [-DAY_US] * 5,
        }
    )
    q = pl.DataFrame(
        {
            "request_id": ["q"],
            "user_id": [1],
            "anchor_item_id": [10],
            "microcat_id": [1],
            "region_id": [1],
        }
    )
    catalogue = pl.DataFrame(
        {
            "item_id": [10, 20, 30, 40],
            "microcat_id": [1, 1, 2, 1],
            "region_id": [1] * 4,
            "location_id": [1] * 4,
        }
    )
    cfg = {"memory_days": 14, "memory_half_life_days": 3.0, "memory_items": 50}
    result = memory_source(events, q, catalogue, 0, cfg)
    assert result["item_id"].to_list() == [20]
    with pytest.raises(ValueError, match="Future"):
        memory_source(
            events.with_columns(pl.lit(1).alias("event_time_offset_us")), q, catalogue, 0, cfg
        )


def test_union_keeps_original_source_flags_and_encodes_missing_sources():
    pool = pl.DataFrame(
        {
            "request_id": ["q", "q"],
            "item_id": [10, 20],
            "score": [0.1, 0.001],
            "rank": [1, 2],
            "source_fixed_rank": [1, 2],
            "source_fixed_native": [1, 1],
        }
    )
    memory = pl.DataFrame(
        {"request_id": ["q"], "item_id": [30], "memory_rank": [1], "memory_strength": [2.0]}
    )
    result = combine(pool, memory, enabled=True, limit=2, offset=60)
    assert result["item_id"].to_list() == [10, 30]
    added = result.filter(pl.col("item_id") == 30)
    assert added["source_memory_native"].item() == 1
    assert added["source_fixed_rank"].item() == 101
    assert added["source_implicit_als_native"].item() == 0
    assert result["rank"].to_list() == [1, 2]
    without = combine(pool, memory, enabled=False, limit=2, offset=60)
    assert without["item_id"].to_list() == [10, 20]
    assert without["source_memory_native"].sum() == 0
    with pytest.raises(ValueError, match="Duplicate"):
        combine(pool, pl.concat([memory, memory]), enabled=True, limit=2, offset=60)


def test_initial_ablation_is_paired_and_no_control_days_are_used():
    from recsys.integration.run import initial_plan

    specs = initial_plan({"train_days": [-6, -5]})
    assert len(specs) == 6
    assert {s["days"][0] for s in specs} == {-6}
    assert {(s["family"], s["memory"]) for s in specs if s["limit"] == 300} == {
        ("light", False),
        ("light", True),
        ("als", False),
        ("als", True),
    }


def test_report_templates_are_valid_python():
    from pathlib import Path

    # Parse the generator and every literal notebook code cell without executing research.
    tree = ast.parse(Path("src/recsys/integration/report.py").read_text(encoding="utf-8"))
    found = 0
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "new_code_cell"
        ):
            arg = node.args[0]
            if any(isinstance(part, ast.JoinedStr) for part in ast.walk(arg)):
                continue
            for literal in ast.walk(arg):
                if isinstance(literal, ast.Constant) and isinstance(literal.value, str):
                    from textwrap import dedent

                    compile(dedent(literal.value).strip(), "notebook", "exec")
                    found += 1
    assert found >= 4
