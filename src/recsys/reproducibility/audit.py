"""Execute notebook copies and collect the exact saved report inputs they use."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import nbformat
from nbclient import NotebookClient

from recsys.notebook_workflow import ORDER


def run(root: Path, notebooks: list[str], output: Path) -> None:
    output.mkdir(exist_ok=True, parents=True)
    manifest = output / "notebook_inputs.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
    for name in notebooks:
        state = output / "progress.json"
        state.write_text(json.dumps({"state": "running", "notebook": name}), encoding="utf-8")
        notebook = nbformat.read(root / "notebooks" / f"{name}.ipynb", as_version=4)
        log = output / "inputs" / f"{name}.txt"
        setup = nbformat.v4.new_code_cell(
            "from recsys.reproducibility.trace import install\n"
            f"install({str(root)!r}, {str(log)!r})"
        )
        notebook.cells.insert(0, setup)
        started = perf_counter()
        try:
            NotebookClient(
                notebook,
                timeout=900,
                kernel_name="python3",
                resources={"metadata": {"path": str(root)}},
            ).execute()
        except Exception as error:
            state.write_text(
                json.dumps({"state": "failed", "notebook": name, "error": str(error)}),
                encoding="utf-8",
            )
            raise
        notebook.cells.pop(0)
        target = output / "executed" / f"{name}.ipynb"
        target.parent.mkdir(exist_ok=True, parents=True)
        nbformat.write(notebook, target)
        inputs = sorted(set(log.read_text(encoding="utf-8").splitlines()))
        records = [row for row in records if row["notebook"] != name]
        records.append({"notebook": name, "seconds": perf_counter() - started, "inputs": inputs})
        (output / "notebook_inputs.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        print(f"Checked {name}: {len(inputs)} inputs", flush=True)
    (output / "progress.json").write_text(
        json.dumps({"state": "completed", "notebooks": len(records)}), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", nargs="+")
    args = parser.parse_args()
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    root = Path.cwd()
    run(root, args.notebooks or ORDER, root / "artifacts/reproducibility-audit-v1")


if __name__ == "__main__":
    main()
