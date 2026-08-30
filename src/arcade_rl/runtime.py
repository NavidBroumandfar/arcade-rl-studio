"""Runtime helpers shared by training, evaluation, and preflight."""

from __future__ import annotations

import importlib
import platform
import sys
from typing import Any

import gymnasium
import numpy as np
import torch


def resolve_device(requested: str | None = None) -> torch.device:
    """Resolve ``auto`` to MPS, CUDA, or CPU and validate explicit choices."""

    choice = (requested or "auto").lower()
    if choice == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(choice)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"unsupported device: {requested}")
    return device


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch global RNGs."""

    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def version_manifest(device: str | None = None) -> dict[str, Any]:
    """Return dependency and host versions used by preflight output."""

    versions: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
        "torch": torch.__version__,
        "device": str(resolve_device(device)),
    }
    try:
        ale = importlib.import_module("ale_py")
        versions["ale_py"] = getattr(ale, "__version__", "unknown")
    except ImportError:
        versions["ale_py"] = "unavailable"
    return versions
