from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import arcade_rl.evaluation as evaluation_module
from arcade_rl.config import AppConfig, EvaluationConfig
from arcade_rl.evaluation import (
    EpisodeResult,
    aggregate_episode_results,
    evaluate_checkpoint,
    evaluate_random,
)


def test_evaluation_aggregation() -> None:
    episodes = (
        EpisodeResult(1, 1.0, 10, True, False),
        EpisodeResult(2, -1.0, 20, True, False),
    )
    aggregate = aggregate_episode_results(episodes)
    assert aggregate["episodes"] == 2
    assert aggregate["mean_reward"] == pytest.approx(0.0)
    assert aggregate["mean_length"] == pytest.approx(15.0)
    assert aggregate["min_reward"] == -1.0


def test_nonzero_evaluation_epsilon_is_rejected() -> None:
    config = replace(AppConfig(), evaluation=EvaluationConfig(epsilon=0.1))
    with pytest.raises(ValueError, match="evaluation.epsilon"):
        evaluate_random(config, episodes=1)


@pytest.mark.parametrize(
    "episode_seeds",
    [([], "non-empty"), ([7, 7], "unique"), ([7, True], "integers")],
)
def test_explicit_episode_seed_protocol_fails_closed(
    episode_seeds: tuple[list[object], str],
) -> None:
    values, message = episode_seeds
    with pytest.raises(ValueError, match=message):
        evaluate_random(AppConfig(), episode_seeds=values)  # type: ignore[arg-type]


def test_explicit_episode_seed_protocol_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_seeds: list[int | None] = []

    class _SeededOneStepEnv(_OneStepEnv):
        def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, object]]:
            reset_seeds.append(seed)
            return np.zeros(self.observation_space.shape, dtype=np.uint8), {}

    monkeypatch.setattr(evaluation_module, "make_env", lambda *args, **kwargs: _SeededOneStepEnv())
    monkeypatch.setattr(evaluation_module, "version_manifest", lambda: {"python": "test"})

    explicit = [17, 3, 91]
    result = evaluate_random(AppConfig(), episode_seeds=explicit)

    assert reset_seeds == explicit
    assert result.episode_seeds == tuple(explicit)
    assert [episode.seed for episode in result.episodes] == explicit
    assert result.to_dict()["episode_seeds"] == explicit


class _ActionSpace:
    n = 2

    def sample(self) -> int:
        return 0


class _ObservationSpace:
    shape = (4, 84, 84)


class _OneStepEnv:
    action_space = _ActionSpace()
    observation_space = _ObservationSpace()

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, object]]:
        del seed
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        del action
        return np.zeros(self.observation_space.shape, dtype=np.uint8), 1.0, True, False, {}

    def close(self) -> None:
        pass


class _FakeNetwork:
    def __init__(self, observation_shape: tuple[int, ...], action_count: int) -> None:
        del observation_shape, action_count

    def to(self, device: torch.device) -> _FakeNetwork:
        del device
        return self

    def eval(self) -> None:
        pass

    def __call__(self, observation: torch.Tensor) -> torch.Tensor:
        del observation
        return torch.tensor([[0.0, 1.0]])


def test_evaluation_result_has_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation_module, "make_env", lambda *args, **kwargs: _OneStepEnv())
    monkeypatch.setattr(
        evaluation_module,
        "resolve_device",
        lambda requested=None: __import__("torch").device("cpu"),
    )
    monkeypatch.setattr(
        evaluation_module,
        "version_manifest",
        lambda: {"python": "test", "device": "auto"},
    )

    result = evaluate_random(AppConfig(), episodes=2, seed=123)
    payload = result.to_dict()
    assert payload["seed"] == 123
    assert payload["device"] == "cpu-environment"
    assert payload["checkpoint"] is None
    assert payload["checkpoint_sha256"] is None
    assert payload["checkpoint_step"] is None
    assert payload["configured_total_steps"] == AppConfig().training.total_steps
    assert payload["evaluation_complete"] is True
    assert payload["checkpoint_status"] is None
    assert payload["checkpoint_training_complete"] is None
    assert payload["config"] == AppConfig().to_dict()
    assert payload["runtime_versions"]["python"] == "test"


def test_checkpoint_evaluation_records_sha256(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint_bytes = b"immutable checkpoint fixture\n" * 100_000
    checkpoint_path = tmp_path / "checkpoint-000050000.pt"
    checkpoint_path.write_bytes(checkpoint_bytes)
    config = AppConfig()

    monkeypatch.setattr(evaluation_module, "make_env", lambda *args, **kwargs: _OneStepEnv())
    monkeypatch.setattr(
        evaluation_module,
        "resolve_device",
        lambda requested=None: torch.device("cpu"),
    )
    monkeypatch.setattr(evaluation_module, "NatureCNN", _FakeNetwork)
    monkeypatch.setattr(
        evaluation_module,
        "load_checkpoint",
        lambda *args, **kwargs: {
            "step": 50_000,
            "config": config.to_dict(),
            "extra": {"status": "running"},
        },
    )
    monkeypatch.setattr(evaluation_module, "version_manifest", lambda: {"python": "test"})

    result = evaluate_checkpoint(config, checkpoint_path, episodes=1, seed=1000, device="cpu")
    payload = result.to_dict()

    assert payload["checkpoint"] == str(checkpoint_path)
    assert payload["checkpoint_sha256"] == hashlib.sha256(checkpoint_bytes).hexdigest()
    assert payload["checkpoint_step"] == 50_000
    assert payload["checkpoint_status"] == "running"
