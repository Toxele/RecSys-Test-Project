import ast
from pathlib import Path

import nbformat

from recsys.notebook_workflow import ORDER, clean_code, finalize


def test_presentation_cleanup_preserves_calculations_and_comments():
    code = """# Keep this explanation; simplify punctuation
x = 4
if x > 0:
    y = x + 1
    conclusion = 'positive'
else:
    y = 0
    conclusion = 'zero'
display(Markdown(conclusion))
display(y)
"""
    cleaned = clean_code(code)
    seen = []
    namespace = {"display": seen.append}
    exec(compile(cleaned, "notebook", "exec"), namespace)
    assert namespace["y"] == 5
    assert seen == [5]
    assert not any(
        isinstance(n, ast.Name) and n.id == "conclusion" for n in ast.walk(ast.parse(cleaned))
    )


def test_findings_move_to_markdown_and_numeric_output_is_preserved():
    cell = nbformat.v4.new_code_cell("x = 2\ndisplay(x)\ndisplay(Markdown('Result'))")
    numeric = nbformat.v4.new_output("display_data", data={"text/plain": "2"})
    cell.outputs = [
        numeric,
        nbformat.v4.new_output("display_data", data={"text/markdown": "Result"}),
    ]
    notebook = nbformat.v4.new_notebook(cells=[cell])
    finalize(notebook)
    assert notebook.cells[0].outputs == [numeric]
    assert notebook.cells[1].cell_type == "markdown"
    assert notebook.cells[1].source == "Result"


def test_execution_order_covers_all_main_notebooks_once():
    files = {
        p.relative_to("notebooks").with_suffix("").as_posix()
        for p in Path("notebooks").rglob("*.ipynb")
        if "[Temp]" not in p.name and not p.stem.endswith("_draft")
    }
    assert len(ORDER) == len(set(ORDER))
    assert set(ORDER) == files


def test_repeated_execution_replaces_findings_without_growing_markdown():
    code = nbformat.v4.new_code_cell("study.interpret('Finding')")
    book = nbformat.v4.new_notebook(
        cells=[
            code,
            nbformat.v4.new_markdown_cell("Finding"),
            nbformat.v4.new_markdown_cell("Finding"),
            nbformat.v4.new_markdown_cell("Authored explanation"),
            nbformat.v4.new_code_cell("x = 2"),
            nbformat.v4.new_markdown_cell("Finding"),
        ]
    )
    for text in ["Finding", "Updated result", "Updated result"]:
        code.outputs = [
            nbformat.v4.new_output("display_data", data={"text/markdown": text}),
            nbformat.v4.new_output("display_data", data={"text/plain": "2"}),
        ]
        finalize(book)
        assert [c.source for c in book.cells if c.cell_type == "markdown"] == [
            text,
            "Authored explanation",
            "Finding",
        ]
        assert book.cells[1].metadata["recsys_generated_by"] == code.id
        assert code.outputs[0].data["text/plain"] == "2"
    previous = nbformat.writes(book)
    finalize(book)
    assert nbformat.writes(book) == previous
