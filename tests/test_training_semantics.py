"""Focused tests for stop, resume, and replay-warmup evidence semantics."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import arcade_rl.training as training_module
from arcade_rl.config import AppConfig, TrainingConfig
from arcade_rl.training import train


class _ActionSpace:
    n = 2

    def __init__(self) -> None:
        self._next = 0

    def sample(self) -> int:
        action = self._next
        self._next = 1 - self._next
        return action


class _ObservationSpace:
    shape = (1, 4, 4)


class _FakeEnv:
    action_space = _ActionSpace()
    observation_space = _ObservationSpace()

    def __init__(self) -> None:
        self._step = 0

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, object]]:
        del seed
        self._step = 0
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        del action
        self._step += 1
        observation = np.full(self.observation_space.shape, self._step, dtype=np.uint8)
        terminated = self._step % 3 == 0
        return observation, 0.0, terminated, False, {}

    def close(self) -> None:
        pass


class _TinyNetwork(nn.Module):
    def __init__(self, observation_shape: tuple[int, ...], action_count: int) -> None:
        super().__init__()
        self.layer = nn.Linear(int(np.prod(observation_shape)), action_count)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        assert observations.dtype == torch.uint8
        return self.layer(observations.float().flatten(1) / 255.0)


def _small_config() -> AppConfig:
    return replace(
        AppConfig(),
        training=TrainingConfig(
            seed=7,
            total_steps=10,
            learning_starts=2,
            train_frequency=1,
            batch_size=2,
            gamma=0.99,
            learning_rate=1e-3,
            replay_capacity=8,
            target_update_frequency=3,
            checkpoint_frequency=3,
            epsilon_start=1.0,
            epsilon_end=0.1,
            epsilon_decay_steps=10,
            max_grad_norm=10.0,
        ),
    )


@pytest.fixture
def fake_training_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training_module, "make_env", lambda *args, **kwargs: _FakeEnv())
    monkeypatch.setattr(training_module, "NatureCNN", _TinyNetwork)
    monkeypatch.setattr(
        training_module,
        "resolve_device",
        lambda requested=None: torch.device("cpu"),
    )


def _metrics(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_bounded_stop_is_explicit_and_absolute(tmp_path: Path, fake_training_runtime: None) -> None:
    result = train(_small_config(), tmp_path / "bounded", device="cpu", max_steps=5)

    assert result.steps == 5
    assert result.status == "bounded_stop"
    entries = _metrics(result.metrics_path)
    assert entries[-1]["type"] == "bounded_stop"
    checkpoint = torch.load(result.checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["step"] == 5
    assert checkpoint["extra"]["status"] == "bounded_stop"
    assert checkpoint["extra"]["target_steps"] == 5


def test_resume_rejects_noop_absolute_stop(tmp_path: Path, fake_training_runtime: None) -> None:
    config = _small_config()
    first = train(config, tmp_path / "resume", device="cpu", max_steps=5)

    with pytest.raises(ValueError, match="absolute stop step"):
        train(
            config,
            tmp_path / "resume",
            device="cpu",
            resume=first.checkpoint_path,
            max_steps=5,
        )


def test_completed_checkpoint_rejects_larger_override_that_cannot_extend_config(
    tmp_path: Path, fake_training_runtime: None
) -> None:
    config = _small_config()
    complete = train(config, tmp_path / "complete", device="cpu")

    with pytest.raises(ValueError, match="already reached"):
        train(
            config,
            tmp_path / "complete",
            device="cpu",
            resume=complete.checkpoint_path,
            max_steps=config.training.total_steps + 5,
        )


def test_resume_restores_episode_and_refills_before_updates(
    tmp_path: Path, fake_training_runtime: None
) -> None:
    config = _small_config()
    first = train(config, tmp_path / "resume", device="cpu", max_steps=6)
    resumed = train(
        config,
        tmp_path / "resume",
        device="cpu",
        resume=first.checkpoint_path,
        max_steps=10,
    )

    entries = _metrics(resumed.metrics_path)
    boundary_index = next(
        index for index, entry in enumerate(entries) if entry["type"] == "resume_boundary"
    )
    boundary = entries[boundary_index]
    assert boundary["status"] == "explicit_warm_restart"
    assert boundary["episode"] == first.episodes
    assert boundary["warmup_required"] == config.training.learning_starts
    resumed_updates = [
        entry for entry in entries[boundary_index + 1 :] if entry["type"] == "update"
    ]
    assert resumed_updates
    assert min(int(entry["step"]) for entry in resumed_updates) >= 8
    assert resumed.episodes > first.episodes
