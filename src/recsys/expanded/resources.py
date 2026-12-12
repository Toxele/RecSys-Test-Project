from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import psutil


@contextmanager
def measure(
    root: Path, stage: str, **details: str | int | float | bool | None
) -> Iterator[dict[str, Any]]:
    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(0.05):
            peak[0] = max(peak[0], process.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    record = {
        "stage": stage,
        "started_utc": datetime.now(UTC).isoformat(),
        "pid": os.getpid(),
        "status": "failed",
        **details,
    }
    started = perf_counter()
    thread.start()
    try:
        yield record
        record["status"] = "completed"
    finally:
        stop.set()
        thread.join()
        record.update(
            seconds=perf_counter() - started,
            baseline_process_rss_bytes=baseline,
            peak_process_rss_bytes=max(peak[0], process.memory_info().rss),
        )
        root.mkdir(parents=True, exist_ok=True)
        with (root / "resources.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
