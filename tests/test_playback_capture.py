"""Checkpoint-backed rgb_array playback capture tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import arcade_rl.playback as playback
from arcade_rl.checkpoint import save_checkpoint
from arcade_rl.config import AppConfig, load_config
from arcade_rl.env import make_env
from arcade_rl.io import sha256_file
from arcade_rl.network import NatureCNN
from arcade_rl.playback import PlaybackGated, capture_checkpoint_playback


class _FakeActionSpace:
    n = 2

    def seed(self, _seed: int) -> None:
        return None


class _FakeEnv:
    observation_space = SimpleNamespace(shape=(4, 84, 84))
    action_space = _FakeActionSpace()

    def __init__(self, *, terminal_after: int | None = 2, render_none: bool = False) -> None:
        self.terminal_after = terminal_after
        self.render_none = render_none
        self.step_count = 0
        self.closed = False

    def reset(self, *, seed: int) -> tuple[np.ndarray, dict]:
        assert seed == 1000
        self.step_count = 0
        return np.zeros((4, 84, 84), dtype=np.uint8), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert action == 1
        self.step_count += 1
        terminated = self.terminal_after is not None and self.step_count >= self.terminal_after
        observation = np.full((4, 84, 84), self.step_count, dtype=np.uint8)
        return observation, 1.5, terminated, False, {}

    def render(self) -> np.ndarray | None:
        if self.render_none:
            return None
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        frame[:, :, 0] = self.step_count * 20
        frame[:, :, 1] = 7
        return frame

    def close(self) -> None:
        self.closed = True


class _FakeNetwork:
    def __init__(self, shape: tuple[int, ...], action_count: int) -> None:
        assert shape == (4, 84, 84)
        assert action_count == 2

    def to(self, _device: torch.device) -> _FakeNetwork:
        return self

    def eval(self) -> _FakeNetwork:
        return self

    def __call__(self, _observation: torch.Tensor) -> torch.Tensor:
        return torch.tensor([[0.0, 1.0]])


def _patch_capture_runtime(
    monkeypatch: pytest.MonkeyPatch,
    config: AppConfig,
    env: _FakeEnv,
) -> None:
    monkeypatch.setattr(playback, "make_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(playback, "NatureCNN", _FakeNetwork)
    monkeypatch.setattr(
        playback,
        "load_checkpoint",
        lambda *args, **kwargs: {
            "config": config.to_dict(),
            "step": config.training.total_steps,
            "extra": {"status": "complete"},
        },
    )


def test_capture_writes_hashed_real_pngs_and_full_episode_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = AppConfig()
    env = _FakeEnv(terminal_after=2)
    _patch_capture_runtime(monkeypatch, config, env)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"trusted-local-checkpoint")

    output = tmp_path / "playback"
    result = capture_checkpoint_playback(config, checkpoint, output, max_frames=5)

    assert env.closed is True
    assert result["policy"] == "greedy_checkpoint"
    assert result["epsilon"] == 0.0
    assert result["frame_count"] == result["steps"] == 2
    assert result["total_reward"] == 3.0
    assert result["terminated"] is True
    assert result["truncated"] is False
    assert result["full_episode"] is True
    assert result["partial"] is False
    assert result["stop_reason"] == "terminated"
    assert result["checkpoint_sha256"] == sha256_file(checkpoint)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest == result
    for index, frame in enumerate(result["frames"]):
        frame_path = output / frame["path"]
        assert frame["index"] == index
        assert frame["sha256"] == sha256_file(frame_path)
        assert frame["bytes"] == frame_path.stat().st_size
        assert (frame["width"], frame["height"]) == (3, 2)
        decoded = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (2, 3, 3)
        assert decoded[0, 0].tolist() == [0, 7, (index + 1) * 20]
    assert not list(output.rglob("*.tmp"))

    repeated_env = _FakeEnv(terminal_after=2)
    _patch_capture_runtime(monkeypatch, config, repeated_env)
    repeated = capture_checkpoint_playback(
        config,
        checkpoint,
        tmp_path / "playback-repeat",
        max_frames=5,
    )
    assert [frame["sha256"] for frame in repeated["frames"]] == [
        frame["sha256"] for frame in result["frames"]
    ]


def test_capture_marks_bounded_stop_as_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = AppConfig()
    _patch_capture_runtime(monkeypatch, config, _FakeEnv(terminal_after=None))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")

    result = capture_checkpoint_playback(
        config,
        checkpoint,
        tmp_path / "bounded",
        max_frames=3,
    )

    assert result["frame_count"] == 3
    assert result["terminated"] is False
    assert result["truncated"] is False
    assert result["full_episode"] is False
    assert result["partial"] is True
    assert result["stop_reason"] == "max_frames_reached"


def test_capture_rejects_invalid_renderer_without_synthetic_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = AppConfig()
    env = _FakeEnv(render_none=True)
    _patch_capture_runtime(monkeypatch, config, env)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "playback"

    with pytest.raises(PlaybackGated, match="real rgb_array"):
        capture_checkpoint_playback(config, checkpoint, output, max_frames=1)

    assert env.closed is True
    assert not output.exists()


def test_capture_rejects_mismatched_or_incomplete_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = AppConfig()
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    env = _FakeEnv()
    monkeypatch.setattr(playback, "make_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(playback, "NatureCNN", _FakeNetwork)
    monkeypatch.setattr(
        playback,
        "load_checkpoint",
        lambda *args, **kwargs: {
            "config": {"wrong": True},
            "step": config.training.total_steps,
            "extra": {"status": "complete"},
        },
    )
    with pytest.raises(PlaybackGated, match="config does not match"):
        capture_checkpoint_playback(config, checkpoint, tmp_path / "mismatch")
    assert not (tmp_path / "mismatch").exists()

    monkeypatch.setattr(
        playback,
        "load_checkpoint",
        lambda *args, **kwargs: {
            "config": config.to_dict(),
            "step": config.training.total_steps - 1,
            "extra": {"status": "bounded_stop"},
        },
    )
    with pytest.raises(PlaybackGated, match="complete training checkpoint"):
        capture_checkpoint_playback(config, checkpoint, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()


@pytest.mark.integration
def test_real_ale_rgb_array_checkpoint_capture(tmp_path: Path) -> None:
    config = load_config("configs/pong_smoke.toml")
    env = make_env(config.environment, training=False, seed=1000)
    try:
        assert env.observation_space.shape is not None
        assert hasattr(env.action_space, "n")
        online = NatureCNN(env.observation_space.shape, int(env.action_space.n))
        target = NatureCNN(env.observation_space.shape, int(env.action_space.n))
    finally:
        env.close()
    optimizer = torch.optim.Adam(online.parameters(), lr=config.training.learning_rate)
    checkpoint = save_checkpoint(
        tmp_path / "checkpoint.pt",
        step=config.training.total_steps,
        config=config,
        online_network=online,
        target_network=target,
        optimizer=optimizer,
        extra={"status": "complete"},
    )

    result = capture_checkpoint_playback(
        config,
        checkpoint,
        tmp_path / "real-playback",
        max_frames=2,
        seed=1000,
        device="cpu",
    )

    assert result["frame_count"] == 2
    assert result["render_mode"] == "rgb_array"
    assert all((tmp_path / "real-playback" / frame["path"]).is_file() for frame in result["frames"])
