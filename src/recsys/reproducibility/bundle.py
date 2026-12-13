"""Transfer the measured inputs of every notebook without copying the dataset."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from recsys.releases import sha256


def signature(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [
        ast.dump(ast.parse("".join(c["source"])))
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    ]
    return hashlib.sha256(json.dumps(code, ensure_ascii=False).encode()).hexdigest()


def safe_path(root: Path, name: str) -> Path:
    part = PurePosixPath(name)
    if (
        part.is_absolute()
        or ".." in part.parts
        or "\\" in name
        or ":" in name
        or not name.startswith("artifacts/")
    ):
        raise ValueError(f"Unsafe report input: {name}")
    result = (root / name).resolve()
    if not result.is_relative_to(root.resolve()) or (result.exists() and not result.is_file()):
        raise ValueError(f"Invalid destination: {name}")
    return result


def pack(root: Path, destination: Path, trace: Path) -> dict:
    records = json.loads(trace.read_text(encoding="utf-8"))
    names = sorted({name for row in records for name in row["inputs"]})
    files = {}
    for name in names:
        source = safe_path(root, name)
        files[name] = {"sha256": sha256(source), "bytes": source.stat().st_size}
    manifest = {
        "format": 1,
        "scope": "saved inputs for all report notebooks, no raw dataset or retraining",
        "notebooks": {
            row["notebook"]: signature(root / "notebooks" / f"{row['notebook']}.ipynb")
            for row in records
        },
        "files": files,
        "data": {
            path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in sorted((root / "dataset/public_dataset").glob("*.parquet"))
        },
    }
    destination.parent.mkdir(exist_ok=True, parents=True)
    temporary = destination.with_suffix(".tmp.zip")
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name in names:
            archive.write(root / name, name)
    temporary.replace(destination)
    return {
        "files": len(files),
        "notebooks": len(records),
        "bytes": destination.stat().st_size,
        "sha256": sha256(destination),
    }


def restore(root: Path, source: Path) -> dict:
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["format"] != 1:
            raise ValueError("Unsupported report bundle")
        for name, metadata in manifest.get("data", {}).items():
            if Path(name).name != name or "\\" in name or ":" in name:
                raise ValueError("Unsafe dataset name")
            raw = root / "dataset/public_dataset" / name
            if not raw.is_file() or raw.stat().st_size != metadata["bytes"]:
                raise ValueError(f"Missing or different raw dataset: {name}")
            if sha256(raw) != metadata["sha256"]:
                raise ValueError(f"Raw dataset checksum differs: {name}")
        expected = {"manifest.json", *manifest["files"]}
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError("Unexpected or duplicate archive members")
        for name, digest in manifest["notebooks"].items():
            notebook = root / "notebooks" / f"{name}.ipynb"
            if (
                not notebook.resolve().is_relative_to((root / "notebooks").resolve())
                or signature(notebook) != digest
            ):
                raise ValueError(f"Notebook code differs from report bundle: {name}")
        # Validate all members before changing any existing project inputs.
        with tempfile.TemporaryDirectory(prefix="recsys-reports-") as temporary:
            staging = Path(temporary)
            for name, metadata in manifest["files"].items():
                target = safe_path(root, name)
                if target.exists() and sha256(target) != metadata["sha256"]:
                    raise ValueError(f"Existing input differs: {name}")
                member = archive.getinfo(name)
                if member.file_size != metadata["bytes"]:
                    raise ValueError(f"Wrong input size: {name}")
                staged = safe_path(staging, name)
                staged.parent.mkdir(exist_ok=True, parents=True)
                with archive.open(member) as reader, staged.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
                if sha256(staged) != metadata["sha256"]:
                    raise ValueError(f"Input checksum differs: {name}")
            for name in manifest["files"]:
                target = safe_path(root, name)
                if not target.exists():
                    target.parent.mkdir(exist_ok=True, parents=True)
                    partial = target.with_name(target.name + ".restore.tmp")
                    shutil.copyfile(staging / name, partial)
                    partial.replace(target)
    return {"files": len(manifest["files"]), "notebooks": len(manifest["notebooks"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "restore"])
    parser.add_argument("--file", type=Path, default=Path("artifacts/notebook-inputs.zip"))
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("artifacts/reproducibility-audit-v1/notebook_inputs.json"),
    )
    args = parser.parse_args()
    result = (
        pack(Path.cwd(), args.file, args.trace)
        if args.action == "pack"
        else restore(Path.cwd(), args.file)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
