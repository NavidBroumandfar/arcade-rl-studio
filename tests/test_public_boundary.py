"""Fail closed when private-source material leaks into the public project tree."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROHIBITED_PARTS = {
    ".venv",
    "__pycache__",
    "iu-private",
    "references",
    "submis" + "sion",
    "work",
}
PROHIBITED_SUFFIXES = {
    ".ckpt",
    ".db",
    ".docx",
    ".gz",
    ".ipynb",
    ".log",
    ".npy",
    ".npz",
    ".onnx",
    ".pdf",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
    ".rom",
    ".safetensors",
    ".sqlite",
    ".sqlite3",
    ".tar",
    ".zip",
}
PROHIBITED_TEXT = {
    "9213" + "1422",
    "dlmai" + "ril",
    "iu international " + "univer" + "sity",
    "assignment" + " evidence",
    "course" + "work repository",
    "course" + "work",
    "student" + " identifier",
    "student" + " number",
    "submis" + "sion",
    "tu" + "tor",
    "turn" + "itin",
    "univer" + "sity",
    "written" + " assignment",
}
MAX_PUBLIC_FILE_BYTES = 5 * 1024 * 1024


def public_files(root: Path = ROOT) -> list[Path]:
    """Return tracked and unignored commit candidates from the independent repo."""

    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return sorted(root / item.decode() for item in result.stdout.split(b"\0") if item)


def test_public_tree_has_no_prohibited_paths_or_artifact_types() -> None:
    violations: list[str] = []
    for path in public_files():
        relative = path.relative_to(ROOT)
        if PROHIBITED_PARTS.intersection(relative.parts):
            violations.append(str(relative))
        if path.suffix.lower() in PROHIBITED_SUFFIXES:
            violations.append(str(relative))
        if path.stat().st_size > MAX_PUBLIC_FILE_BYTES:
            violations.append(f"{relative} (larger than 5 MiB)")
    assert not violations, "prohibited public artifacts: " + ", ".join(violations)


@pytest.mark.parametrize("path", public_files())
def test_public_text_has_no_private_or_academic_tokens(path: Path) -> None:
    content = path.read_bytes().lower()
    matches = sorted(token for token in PROHIBITED_TEXT if token.encode() in content)
    assert not matches, f"{path.relative_to(ROOT)} contains prohibited tokens: {matches}"
