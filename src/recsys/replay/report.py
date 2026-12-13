"""Render canonical baseline reports from completed corrected model runs."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import polars as pl

from recsys.baseline_data import BaselineConfig, prepare_all
from recsys.metrics import query_metrics, summarize_metrics


def markdown_findings(nb: nbformat.NotebookNode) -> None:
    """Store computed prose in the next existing Markdown cell, preserving the section layout."""
    for position, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        findings = [output.get("data", {}).get("text/markdown") for output in cell.outputs]
        findings = [text for text in findings if text]
        if not findings:
            continue
        remove = set()
        for statement in ast.parse(cell.source).body:
            if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
                continue
            call = statement.value
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "display"
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Call)
                and isinstance(call.args[0].func, ast.Name)
                and call.args[0].func.id == "Markdown"
            ):
                remove.update(range(statement.lineno - 1, statement.end_lineno))
        cell.source = "\n".join(
            line for n, line in enumerate(cell.source.splitlines()) if n not in remove
        )
        cell.outputs = [
            output for output in cell.outputs if not output.get("data", {}).get("text/markdown")
        ]
        target = next(c for c in nb.cells[position + 1 :] if c.cell_type == "markdown")
        heading, separator, body = target.source.partition("\n\n")
        target.source = heading + "\n\n" + "\n\n".join(findings) + separator + body


def render() -> None:
    from recsys.notebook_workflow import execute

    config = BaselineConfig.load(Path("configs/experiments/baseline_replay.toml"))
    paths = [path for _, role, path in prepare_all(config) if role == "test"]
    queries = pl.concat([pl.read_parquet(path / "queries.parquet") for path in paths])
    targets = pl.concat([pl.read_parquet(path / "targets.parquet") for path in paths])
    output = Path("artifacts/reranking-corrected-replay-v1")
    rows = []
    for method in pl.read_csv(output / "comparison.csv")["method"].unique():
        predictions = pl.read_parquet(output / method / "test_predictions.parquet")
        metrics = summarize_metrics(
            query_metrics(queries, targets, predictions.filter(pl.col("rank") <= 10))
        )
        rows.append(
            {
                "method": method,
                "split": "test",
                "recall_10_positive": metrics["recall_100_positive"],
            }
        )
    pl.DataFrame(rows).write_csv(output / "shortlist_metrics.csv")
    execute(Path.cwd(), ["baselines/01_classic_comparison", "baselines/02_reranking_comparison"])


if __name__ == "__main__":
    render()
