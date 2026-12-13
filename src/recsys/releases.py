"""Versioned model artifacts, integrity checks and validation reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Release:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
        if self.manifest["format"] != 1:
            raise ValueError("Unsupported model release format")

    def file(self, kind: str) -> Path:
        path = (self.path.parent / self.manifest[f"{kind}_file"]).resolve()
        if not path.is_relative_to(self.path.parent):
            raise ValueError("Model release file escapes its bundle")
        return path

    def digest(self, kind: str) -> str:
        return self.manifest["files"][self.file(kind).name]

    def verify(self) -> None:
        for kind in ["model", "metadata"]:
            if sha256(self.file(kind)) != self.digest(kind):
                raise ValueError(f"Release {kind} checksum differs")

    @property
    def validation(self) -> dict:
        path = self.file("validation")
        if sha256(path) != self.digest("validation"):
            raise ValueError("Validation report checksum differs")
        return json.loads(path.read_text(encoding="utf-8"))
