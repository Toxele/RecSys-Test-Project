"""Execute report notebooks in research order without starting model-training jobs."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import subprocess
import tokenize
from pathlib import Path
from time import perf_counter

import nbformat
from nbclient import NotebookClient

ORDER = [
    "01_data_and_validation",
    "time/01_activity_trend",
    "users/01_activity_and_repeats",
    "intent/01_repeats_and_contact",
    "validation/01_temporal_protocol",
    "validation/02_target_losses",
    "experiments/01_baseline_comparison",
    "baselines/01_classic_comparison",
    "baselines/02_reranking_comparison",
    "baselines/03_retrieval_benchmark",
    "experiments/02_training_sampling",
    "users/02_quality_by_history",
    "users/03_active_users",
    "users/04_history_structure",
    "users/05_market_history",
    "baselines/04_source_budget",
    "experiments/04_memory_ranker",
    "experiments/05_integrated_retrieval",
    "validation/03_cold_target_audit",
    "experiments/06_ranking_errors_and_features",
    "representations/01_user_vs_anchor",
    "representations/02_als_missed_targets",
    "representations/03_sparse_item_coverage",
    "experiments/07_full_als_and_matched_ranks",
    "retrieval/01_multiday_covisitation",
    "experiments/08_multiday_ranking",
    "representations/04_gpu_complementary_pilot",
    "representations/05_retrieval_negatives",
    "validation/04_robustness",
    "retrieval/02_directed_transitions",
    "00_research_map",
]


def prose_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return False
    return node.func.id == "conclusion" or (
        node.func.id == "display"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Name)
        and node.args[0].func.id == "Markdown"
    )


class ProseCleaner(ast.NodeTransformer):
    def visit_Expr(self, node: ast.Expr) -> ast.AST | None:
        return None if prose_call(node.value) else self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST | None:
        return None if node.name == "conclusion" else self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> ast.AST | None:
        if any(isinstance(t, ast.Name) and t.id == "conclusion" for t in node.targets):
            return None
        return self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST | None:
        if node.module == "IPython.display":
            node.names = [n for n in node.names if n.name != "Markdown"]
        return node if node.names else None

    def visit_If(self, node: ast.If) -> ast.AST | None:
        self.generic_visit(node)
        if not node.body and not node.orelse:
            return None
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_For(self, node: ast.For) -> ast.AST | None:
        self.generic_visit(node)
        return node if node.body else None


def clean_code(source: str) -> str:
    original = ast.parse(source)
    statements = [
        (id(n), n.lineno, n.end_lineno) for n in ast.walk(original) if isinstance(n, ast.stmt)
    ]
    tree = ast.fix_missing_locations(ProseCleaner().visit(original))
    kept = {id(n) for n in ast.walk(tree) if isinstance(n, ast.stmt)}
    removed = {
        line
        for identity, start, end in statements
        if identity not in kept
        for line in range(start - 1, end)
    }
    text = "\n".join(line for i, line in enumerate(source.splitlines()) if i not in removed)
    try:
        ast.parse(text)
    except SyntaxError:
        text = ast.unparse(tree)
    lines = text.splitlines()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            line, column = token.start
            lines[line - 1] = lines[line - 1][:column] + token.string.replace(";", ".").replace(
                "—", ","
            )
    text = "\n".join(lines)
    # Keep separate input loading, calculations, tables and plots visually distinct.
    lines = text.splitlines()
    starts = set()
    last = None
    for statement in ast.parse(text).body:
        calls = [n for n in ast.walk(statement) if isinstance(n, ast.Call)]
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            kind = "imports"
        elif any(isinstance(c.func, ast.Name) and c.func.id == "display" for c in calls):
            kind = "table"
        elif any(
            isinstance(c.func, ast.Attribute)
            and c.func.attr
            in ["plot", "bar", "barh", "subplots", "show", "tight_layout", "close", "savefig"]
            for c in calls
        ):
            kind = "plot"
        else:
            kind = "calculate"
        if last is not None and kind != last:
            starts.add(statement.lineno - 1)
        last = kind
    text = "\n".join(("\n" if n in starts else "") + line for n, line in enumerate(lines))
    from shutil import which

    formatter = which("ruff") or str(Path(os.sys.executable).parent / "ruff.exe")
    result = subprocess.run(
        [formatter, "format", "--stdin-filename", "cell.py", "-"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if ast.dump(tree) != ast.dump(
        ast.fix_missing_locations(ProseCleaner().visit(ast.parse(result)))
    ):
        raise ValueError("Notebook formatting changed its calculation tree")
    return result


def finalize(notebook: nbformat.NotebookNode) -> None:
    cells = []
    removed = set()
    for index, cell in enumerate(notebook.cells):
        if index in removed:
            continue
        if cell.cell_type != "code":
            cells.append(cell)
            continue
        findings = [o.get("data", {}).get("text/markdown") for o in cell.outputs]
        findings = [text for text in findings if text]
        if findings:
            owner = cell.id
            text = "\n\n".join(findings)
            emitted = {" ".join(value.split()) for value in [text, *findings]}
            # Replace earlier generated findings, retaining surrounding authored prose.
            for position in range(index + 1, len(notebook.cells)):
                previous = notebook.cells[position]
                if previous.cell_type == "code":
                    break
                if previous.cell_type == "markdown" and (
                    previous.metadata.get("recsys_generated_by") == owner
                    or " ".join(previous.source.split()) in emitted
                ):
                    removed.add(position)
        cell.outputs = [o for o in cell.outputs if not o.get("data", {}).get("text/markdown")]
        cell.source = clean_code(cell.source)
        if cell.source.strip():
            cells.append(cell)
        if findings:
            finding = nbformat.v4.new_markdown_cell(text)
            finding.metadata["recsys_generated_by"] = owner
            cells.append(finding)
    notebook.cells = cells


def execute(root: Path, names: list[str] | None = None, *, resume: bool = False) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    state = root / "artifacts/notebook-refresh-v1"
    state.mkdir(exist_ok=True, parents=True)
    timing_path = state / "execution_times.json"
    timings = (
        json.loads(timing_path.read_text(encoding="utf-8"))
        if resume and timing_path.exists()
        else []
    )
    completed = {row["notebook"]: row for row in timings}
    selected = (
        [
            name.replace("\\", "/")
            .removeprefix("./")
            .removeprefix("notebooks/")
            .removesuffix(".ipynb")
            for name in names
        ]
        if names
        else ORDER
    )
    if any(name not in ORDER for name in selected):
        raise ValueError("Unknown report path. Use a notebook from the project execution order.")
    for name in selected:
        path = root / "notebooks" / f"{name}.ipynb"
        if (
            resume
            and name in completed
            and completed[name].get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            continue
        timings = [row for row in timings if row["notebook"] != name]
        (state / "execution_progress.json").write_text(
            json.dumps({"state": "running", "notebook": name}), encoding="utf-8"
        )
        notebook = nbformat.read(path, as_version=4)
        start = perf_counter()
        try:
            NotebookClient(
                notebook, timeout=600, resources={"metadata": {"path": str(root)}}
            ).execute()
        except Exception as error:
            (state / "execution_progress.json").write_text(
                json.dumps({"state": "failed", "notebook": name, "error": str(error)}),
                encoding="utf-8",
            )
            raise
        finalize(notebook)
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        timings.append(
            {
                "notebook": name,
                "seconds": perf_counter() - start,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        (state / "execution_times.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
        print(f"Executed {name}: {timings[-1]['seconds']:.1f}s", flush=True)
    (state / "execution_progress.json").write_text(
        json.dumps({"state": "completed", "notebooks": len(timings)}), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    execute(Path.cwd(), args.notebooks, resume=args.resume)


if __name__ == "__main__":
    main()
