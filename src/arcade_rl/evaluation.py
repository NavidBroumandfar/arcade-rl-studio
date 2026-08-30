"""Exploration-free checkpoint evaluation and random-policy baseline."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .config import AppConfig, load_config
from .env import make_env
from .io import atomic_write_json
from .network import NatureCNN
from .runtime import resolve_device, version_manifest


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    episode: int
    reward: float
    length: int
    terminated: bool
    truncated: bool
    # ``None`` is retained as a backwards-compatible default for callers that
    # construct fixtures directly.  Engine-produced records always carry the
    # explicit reset seed so the registry can verify the raw episode ledger.
    seed: int | None = None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    policy: str
    env_id: str
    episodes: tuple[EpisodeResult, ...]
    aggregate: dict[str, float | int]
    checkpoint: str | None = None
    checkpoint_sha256: str | None = None
    seed: int = 0
    device: str = "unknown"
    checkpoint_step: int | None = None
    configured_total_steps: int = 0
    evaluation_complete: bool = False
    checkpoint_status: str | None = None
    checkpoint_training_complete: bool | None = None
    config: dict[str, Any] = field(default_factory=dict)
    runtime_versions: dict[str, Any] = field(default_factory=dict)
    # Keep the ordered protocol sequence at the evaluation envelope as well as
    # on every raw episode.  This makes the artifact self-describing without
    # asking a consumer to infer a range from the first seed.
    episode_seeds: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "env_id": self.env_id,
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "seed": self.seed,
            "device": self.device,
            "checkpoint_step": self.checkpoint_step,
            "configured_total_steps": self.configured_total_steps,
            "evaluation_complete": self.evaluation_complete,
            "checkpoint_status": self.checkpoint_status,
            "checkpoint_training_complete": self.checkpoint_training_complete,
            "episode_seeds": list(
                self.episode_seeds
                or tuple(episode.seed for episode in self.episodes if episode.seed is not None)
            ),
            "config": dict(self.config),
            "runtime_versions": dict(self.runtime_versions),
            "episodes": [asdict(episode) for episode in self.episodes],
            "aggregate": dict(self.aggregate),
        }

    def write_json(self, path: str | Path) -> Path:
        return atomic_write_json(path, self.to_dict())


def aggregate_episode_results(
    episodes: list[EpisodeResult] | tuple[EpisodeResult, ...],
) -> dict[str, float | int]:
    """Aggregate rewards and episode lengths without inventing missing values."""

    if not episodes:
        raise ValueError("at least one episode is required")
    rewards = np.asarray([episode.reward for episode in episodes], dtype=np.float64)
    lengths = np.asarray([episode.length for episode in episodes], dtype=np.float64)
    return {
        "episodes": len(episodes),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std()),
        "min_reward": float(rewards.min()),
        "max_reward": float(rewards.max()),
        "mean_length": float(lengths.mean()),
        "std_length": float(lengths.std()),
        "total_reward": float(rewards.sum()),
    }


def _as_config(config: AppConfig | str | Path) -> AppConfig:
    if isinstance(config, AppConfig):
        config.validate()
        return config
    return load_config(config)


def _validate_evaluation_config(config: AppConfig) -> None:
    """Reject exploration settings the baseline evaluator would ignore."""

    if config.evaluation.epsilon != 0.0:
        raise ValueError(
            "baseline evaluation requires evaluation.epsilon == 0.0; "
            "non-zero exploration is not implemented"
        )


def _validate_episode_seeds(
    episode_seeds: Sequence[int] | None,
    *,
    episodes: int | None,
    seed: int | None,
    default_seed: int,
) -> tuple[int, ...]:
    """Return the exact ordered episode seed protocol for an evaluation.

    ``seed`` and ``episodes`` remain supported for the original focused CLI.
    A caller that supplies ``episode_seeds`` opts into an explicit protocol;
    no range is reconstructed from that sequence.  Strict validation here is
    intentional because the registry uses the raw sequence as provenance.
    """

    if episodes is not None and (
        not isinstance(episodes, int) or isinstance(episodes, bool) or episodes < 1
    ):
        raise ValueError("episodes must be a positive integer")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer")

    if episode_seeds is not None:
        if isinstance(episode_seeds, (str, bytes, bytearray)):
            raise ValueError("episode_seeds must be a non-empty sequence of integers")
        try:
            values = tuple(episode_seeds)
        except TypeError as exc:
            raise ValueError("episode_seeds must be a non-empty sequence of integers") from exc
        if not values:
            raise ValueError("episode_seeds must be non-empty")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
            raise ValueError("episode_seeds must contain integers")
        if len(set(values)) != len(values):
            raise ValueError("episode_seeds must contain unique values")
        if episodes is not None and len(values) != episodes:
            raise ValueError("episodes must match the length of episode_seeds")
        if seed is not None and values[0] != seed:
            raise ValueError("seed must equal the first explicit episode seed")
        return values

    episode_count = episodes
    if episode_count is None:
        episode_count = 1
    base_seed = default_seed if seed is None else seed
    return tuple(base_seed + index for index in range(episode_count))


def _checkpoint_sha256(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for the checkpoint bytes."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_episodes(
    config: AppConfig,
    *,
    action_fn: Callable[[np.ndarray, Any], int],
    policy: str,
    episodes: int | None,
    seed: int | None,
    episode_seeds: Sequence[int] | None = None,
    checkpoint: str | None = None,
    checkpoint_sha256: str | None = None,
    device: str,
    checkpoint_step: int | None = None,
    checkpoint_status: str | None = None,
) -> EvaluationResult:
    seeds = _validate_episode_seeds(
        episode_seeds,
        episodes=episodes,
        seed=seed,
        default_seed=config.evaluation.seed,
    )
    episode_count = len(seeds)
    env = make_env(config.environment, training=False, seed=seeds[0])
    results: list[EpisodeResult] = []
    try:
        for episode_index, episode_seed in enumerate(seeds):
            observation, _ = env.reset(seed=episode_seed)
            observation = np.asarray(observation)
            reward_total = 0.0
            length = 0
            terminated = False
            truncated = False
            while not terminated and not truncated:
                action = int(action_fn(observation, env))
                observation, reward, terminated, truncated, _ = env.step(action)
                observation = np.asarray(observation)
                reward_total += float(reward)
                length += 1
            results.append(
                EpisodeResult(
                    episode=episode_index + 1,
                    reward=reward_total,
                    length=length,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    seed=episode_seed,
                )
            )
    finally:
        env.close()
    result_tuple = tuple(results)
    return EvaluationResult(
        policy=policy,
        env_id=config.environment.env_id,
        episodes=result_tuple,
        aggregate=aggregate_episode_results(result_tuple),
        checkpoint=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        seed=seeds[0],
        device=device,
        checkpoint_step=checkpoint_step,
        configured_total_steps=config.training.total_steps,
        evaluation_complete=len(result_tuple) == episode_count,
        checkpoint_status=checkpoint_status,
        checkpoint_training_complete=(
            checkpoint_status == "complete"
            and checkpoint_step is not None
            and checkpoint_step >= config.training.total_steps
        )
        if checkpoint is not None
        else None,
        config=config.to_dict(),
        runtime_versions={**version_manifest(), "device": device},
        episode_seeds=seeds,
    )


def evaluate_random(
    config: AppConfig | str | Path,
    *,
    episodes: int | None = None,
    seed: int | None = None,
    episode_seeds: Sequence[int] | None = None,
) -> EvaluationResult:
    """Evaluate the environment's seeded random action baseline."""

    app_config = _as_config(config)
    _validate_evaluation_config(app_config)
    requested_episodes = (
        app_config.evaluation.episodes if episodes is None and episode_seeds is None else episodes
    )
    _validate_episode_seeds(
        episode_seeds,
        episodes=requested_episodes,
        seed=seed,
        default_seed=app_config.evaluation.seed,
    )

    def random_action(_observation: np.ndarray, env: Any) -> int:
        return int(env.action_space.sample())

    return _run_episodes(
        app_config,
        action_fn=random_action,
        policy="random",
        episodes=requested_episodes,
        seed=seed,
        episode_seeds=episode_seeds,
        device="cpu-environment",
    )


def evaluate_checkpoint(
    config: AppConfig | str | Path,
    checkpoint_path: str | Path,
    *,
    episodes: int | None = None,
    seed: int | None = None,
    episode_seeds: Sequence[int] | None = None,
    device: str | torch.device | None = None,
) -> EvaluationResult:
    """Evaluate a saved checkpoint with exploration disabled (argmax actions)."""

    app_config = _as_config(config)
    _validate_evaluation_config(app_config)
    requested_episodes = (
        app_config.evaluation.episodes if episodes is None and episode_seeds is None else episodes
    )
    seeds = _validate_episode_seeds(
        episode_seeds,
        episodes=requested_episodes,
        seed=seed,
        default_seed=app_config.evaluation.seed,
    )
    episode_count = len(seeds)
    resolved_device = resolve_device(str(device) if device is not None else None)
    checkpoint_file = Path(checkpoint_path)
    env = make_env(app_config.environment, training=False, seed=seeds[0])
    try:
        if env.observation_space.shape is None or not hasattr(env.action_space, "n"):
            raise ValueError(
                "checkpoint evaluation requires fixed observations and discrete actions"
            )
        network = NatureCNN(
            tuple(int(value) for value in env.observation_space.shape),
            int(env.action_space.n),
        ).to(resolved_device)
        checkpoint_value = load_checkpoint(
            checkpoint_file,
            online_network=network,
            map_location=resolved_device,
        )
        checkpoint_config = checkpoint_value.get("config")
        if checkpoint_config is not None and checkpoint_config != app_config.to_dict():
            raise ValueError("checkpoint config does not match current config")
        network.eval()
        checkpoint_step = int(checkpoint_value.get("step", 0))
        checkpoint_status = str(checkpoint_value.get("extra", {}).get("status", "unknown"))
        checkpoint_digest = _checkpoint_sha256(checkpoint_file)

        def greedy_action(observation: np.ndarray, _env: Any) -> int:
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.uint8).to(resolved_device)
                return int(network(tensor.unsqueeze(0)).argmax(dim=1).item())

        # The outer env is used by _run_episodes only for its action space and
        # is closed before a second, equivalently configured env is constructed.
    finally:
        env.close()
    result = _run_episodes(
        app_config,
        action_fn=greedy_action,
        policy="checkpoint",
        episodes=episode_count,
        seed=seeds[0],
        episode_seeds=seeds,
        checkpoint=str(checkpoint_file),
        checkpoint_sha256=checkpoint_digest,
        device=str(resolved_device),
        checkpoint_step=checkpoint_step,
        checkpoint_status=checkpoint_status,
    )
    return result
