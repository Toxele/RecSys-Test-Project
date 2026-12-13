"""Record actual notebook inputs, including native Polars readers and cache markers."""

from __future__ import annotations

import functools
import glob
import os
import sys
from collections.abc import Callable
from pathlib import Path


def install(root: str, output: str) -> None:
    import polars as pl

    project = Path(root).resolve()
    destination = Path(output)
    destination.parent.mkdir(exist_ok=True, parents=True)
    handle = destination.open("w", encoding="utf-8")
    exists, is_file = Path.exists, Path.is_file
    found: set[str] = set()
    busy = False

    def record(value: object) -> None:
        nonlocal busy
        if busy:
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                record(item)
            return
        if not isinstance(value, (str, os.PathLike)):
            return
        busy = True
        try:
            raw = os.fspath(value)
            paths = glob.glob(raw, recursive=True) if glob.has_magic(raw) else [raw]
            for name in paths:
                path = Path(name).resolve()
                if not path.is_relative_to(project) or not is_file(path):
                    continue
                relative = path.relative_to(project).as_posix()
                if not relative.startswith("artifacts/") or relative.startswith(
                    "artifacts/reproducibility-audit-v1/"
                ):
                    continue
                if relative not in found:
                    found.add(relative)
                    handle.write(relative + "\n")
                    handle.flush()
        finally:
            busy = False

    def audit(event: str, args: tuple) -> None:
        if event == "open" and not (args[2] & os.O_WRONLY):
            record(args[0])

    def checked_exists(path: Path) -> bool:
        result = exists(path)
        if result:
            record(path)
        return result

    def reader[**P, T](original: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(original)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            record(args[0] if args else kwargs.get("source"))
            return original(*args, **kwargs)

        return wrapped

    for name in ["read_parquet", "scan_parquet", "read_csv", "scan_csv", "read_ipc", "scan_ipc"]:
        setattr(pl, name, reader(getattr(pl, name)))
    Path.exists = checked_exists
    sys.addaudithook(audit)
