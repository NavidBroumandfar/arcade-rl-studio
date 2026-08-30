from __future__ import annotations

import json
from pathlib import Path

import pytest

from arcade_rl.io import atomic_write_json, canonical_json_hash, sha256_file


def test_atomic_json_and_hashes_are_stable(tmp_path: Path) -> None:
    path = atomic_write_json(tmp_path / "nested" / "record.json", {"b": 2, "a": 1})

    assert json.loads(path.read_text()) == {"a": 1, "b": 2}
    assert canonical_json_hash({"a": 1, "b": 2}) == canonical_json_hash({"b": 2, "a": 1})
    assert len(sha256_file(path)) == 64
    assert not list(path.parent.glob("*.tmp"))


def test_atomic_json_rejects_nonfinite_values_without_partial_output(tmp_path: Path) -> None:
    path = tmp_path / "record.json"

    with pytest.raises(ValueError):
        atomic_write_json(path, {"loss": float("nan")})

    assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))
