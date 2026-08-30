"""Local checkpoint save/restore, including practical random-state capture."""

from __future__ import annotations

import copy
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def capture_rng_state(*, numpy_generator: np.random.Generator | None = None) -> dict[str, Any]:
    """Capture Python, NumPy, torch, and optionally a local Generator state."""

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["torch_mps"] = torch.mps.get_rng_state()
    if numpy_generator is not None:
        state["numpy_generator"] = copy.deepcopy(numpy_generator.bit_generator.state)
    return state


def restore_rng_state(
    state: Mapping[str, Any], *, numpy_generator: np.random.Generator | None = None
) -> None:
    """Restore any random states present in a checkpoint."""

    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        # ``torch.load(map_location=...)`` also relocates RNG tensors.  The
        # default CPU generator requires a CPU ByteTensor even when model and
        # optimizer state are restored onto MPS or CUDA.
        torch.set_rng_state(state["torch"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    if "torch_mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"].cpu())
    if numpy_generator is not None and "numpy_generator" in state:
        numpy_generator.bit_generator.state = copy.deepcopy(state["numpy_generator"])


def save_checkpoint(
    path: str | Path,
    *,
    step: int,
    config: Mapping[str, Any] | Any,
    online_network: nn.Module,
    target_network: nn.Module,
    optimizer: torch.optim.Optimizer,
    rng_state: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Save a complete local checkpoint and return its path."""

    if hasattr(config, "to_dict"):
        config_value = config.to_dict()
    elif hasattr(config, "__dataclass_fields__"):
        from dataclasses import asdict

        config_value = asdict(config)
    else:
        config_value = dict(config)
    checkpoint: dict[str, Any] = {
        "step": int(step),
        "config": config_value,
        "online_state_dict": online_network.state_dict(),
        "target_state_dict": target_network.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": dict(rng_state or capture_rng_state()),
    }
    if extra:
        checkpoint["extra"] = dict(extra)
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=checkpoint_path.parent,
        prefix=f".{checkpoint_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as checkpoint_file:
            torch.save(checkpoint, checkpoint_file)
            checkpoint_file.flush()
            os.fsync(checkpoint_file.fileno())
        os.replace(temporary_name, checkpoint_path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    *,
    online_network: nn.Module | None = None,
    target_network: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = False,
    numpy_generator: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and optionally hydrate supplied model/optimizer objects."""

    checkpoint = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a mapping")
    if online_network is not None:
        online_network.load_state_dict(checkpoint["online_state_dict"])
    if target_network is not None:
        target_network.load_state_dict(checkpoint["target_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng and checkpoint.get("rng_state"):
        restore_rng_state(checkpoint["rng_state"], numpy_generator=numpy_generator)
    return checkpoint
