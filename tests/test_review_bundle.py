import hashlib
import json
import zipfile

import pytest

from recsys.review_bundle import pack, required, unpack


def test_bundle_restores_inputs_and_refuses_overwrite(tmp_path):
    source, target = tmp_path / "source", tmp_path / "clone"
    for name in required(False):
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(name.encode())
    archive = tmp_path / "review.zip"
    pack(source, archive, False)
    unpack(target, archive)
    assert (target / required(False)[0]).read_bytes() == required(False)[0].encode()
    (target / required(False)[0]).write_text("different")
    with pytest.raises(ValueError, match="Existing input differs"):
        unpack(target, archive)


def test_bundle_rejects_unexpected_path_before_writing(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(
            "manifest.json",
            json.dumps({"format": 1, "files": {"../outside": hashlib.sha256(b"x").hexdigest()}}),
        )
        z.writestr("../outside", b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        unpack(tmp_path / "clone", archive)
    assert not (tmp_path / "outside").exists()
