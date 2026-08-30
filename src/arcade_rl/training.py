"""Minimal online DQN training loop with local JSONL/checkpoint evidence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from .checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from .config import AppConfig, load_config
from .dqn import compute_bellman_targets, gather_action_q_values, huber_td_loss
from .env import make_env
from .network import NatureCNN
from .replay import ReplayBuffer
from .runtime import resolve_device, seed_everything
from .schedules import EpsilonSchedule, epsilon_after_warmup, select_action


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Paths and counters produced by :func:`train`."""

    steps: int
    updates: int
    episodes: int
    checkpoint_path: Path
    metrics_path: Path
    device: str
    status: str = "complete"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["checkpoint_path"] = str(self.checkpoint_path)
        value["metrics_path"] = str(self.metrics_path)
        return value


def _as_config(config: AppConfig | str | Path) -> AppConfig:
    if isinstance(config, AppConfig):
        config.validate()
        return config
    return load_config(config)


def _write_metric(handle: Any, payload: dict[str, Any]) -> None:
    handle.write(json.dumps(payload, sort_keys=True) + "\n")
    handle.flush()


def _metric_path(path: str | Path, run_path: Path) -> str:
    """Return a portable run-relative path without exposing a host path."""

    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(run_path.resolve()).as_posix()
    except ValueError:
        # A resume checkpoint can live in a parent run.  Its immutable SHA and
        # parent ID belong in registry provenance; metrics retain only a safe
        # diagnostic filename.
        return candidate.name


def _checkpoint(
    path: Path,
    *,
    step: int,
    config: AppConfig,
    online_network: NatureCNN,
    target_network: NatureCNN,
    optimizer: torch.optim.Optimizer,
    exploration_rng: np.random.Generator,
    updates: int,
    replay_size: int,
    episode_count: int,
    status: str,
    configured_total_steps: int,
    target_steps: int,
) -> Path:
    return save_checkpoint(
        path,
        step=step,
        config=config,
        online_network=online_network,
        target_network=target_network,
        optimizer=optimizer,
        rng_state=capture_rng_state(numpy_generator=exploration_rng),
        extra={
            "updates": updates,
            "replay_size": replay_size,
            "episode_count": episode_count,
            "status": status,
            "configured_total_steps": configured_total_steps,
            "target_steps": target_steps,
        },
    )


def train(
    config: AppConfig | str | Path,
    run_dir: str | Path,
    *,
    device: str | torch.device | None = None,
    resume: str | Path | None = None,
    max_steps: int | None = None,
) -> TrainingResult:
    """Train DQN for the configured number of environment transitions.

    ``max_steps`` is an optional absolute stop-step override useful for a
    smoke run. A resume restores model, optimizer, global step, episode count,
    and random states; replay and in-progress environment state are not
    serialized. Every resume therefore performs an explicit warm restart:
    the environment resets and ``learning_starts`` fresh transitions are
    collected before any update.
    """

    app_config = _as_config(config)
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    metrics_path = run_path / "metrics.jsonl"
    checkpoint_path = run_path / "checkpoint.pt"
    resolved_device = resolve_device(str(device) if device is not None else None)
    seed_everything(app_config.training.seed)
    exploration_rng = np.random.default_rng(app_config.training.seed)
    epsilon_schedule = EpsilonSchedule(
        start=app_config.training.epsilon_start,
        end=app_config.training.epsilon_end,
        decay_steps=app_config.training.epsilon_decay_steps,
    )

    env = make_env(
        app_config.environment,
        training=True,
        seed=app_config.training.seed,
    )
    try:
        if not hasattr(env.action_space, "n") or env.action_space.n is None:
            raise ValueError("DQN requires a discrete environment action space")
        if env.observation_space.shape is None:
            raise ValueError("environment must expose a fixed-shape observation space")
        observation_shape = tuple(int(value) for value in env.observation_space.shape)
        action_count = int(env.action_space.n)
        online_network = NatureCNN(observation_shape, action_count).to(resolved_device)
        target_network = NatureCNN(observation_shape, action_count).to(resolved_device)
        target_network.load_state_dict(online_network.state_dict())
        optimizer = torch.optim.Adam(
            online_network.parameters(), lr=app_config.training.learning_rate
        )
        step = 0
        updates = 0
        episode_count = 0
        resumed_from: str | None = None
        if resume is not None:
            checkpoint = load_checkpoint(
                resume,
                online_network=online_network,
                target_network=target_network,
                optimizer=optimizer,
                map_location=resolved_device,
                restore_rng=True,
                numpy_generator=exploration_rng,
            )
            checkpoint_config = checkpoint.get("config")
            if checkpoint_config is not None and checkpoint_config != app_config.to_dict():
                raise ValueError("resume checkpoint config does not match current config")
            step = int(checkpoint.get("step", 0))
            checkpoint_extra = checkpoint.get("extra", {})
            updates = int(checkpoint_extra.get("updates", 0))
            episode_count = int(checkpoint_extra.get("episode_count", 0))
            resumed_from = _metric_path(resume, run_path)

        configured_total_steps = app_config.training.total_steps
        if max_steps is not None:
            if max_steps < 1:
                raise ValueError("max_steps must be positive")
            if max_steps <= step:
                raise ValueError(
                    "max_steps is an absolute stop step and must be greater than "
                    f"the restored step ({step})"
                )
            target_steps = min(configured_total_steps, max_steps)
        else:
            target_steps = configured_total_steps
        if target_steps < step:
            raise ValueError(
                "configured total_steps is below the restored checkpoint step "
                f"({step}); use a compatible configuration"
            )
        if resumed_from is not None and target_steps == step:
            raise ValueError(
                "resume target stop step must be greater than the restored step "
                f"({step}); this checkpoint already reached the requested budget"
            )
        replay = ReplayBuffer(
            app_config.training.replay_capacity,
            observation_shape,
            seed=app_config.training.seed,
        )
        observation, _ = env.reset(seed=app_config.training.seed)
        observation = np.asarray(observation)
        episode_reward = 0.0
        episode_length = 0
        last_checkpoint = checkpoint_path
        mode = "a" if resume is not None and metrics_path.exists() else "w"
        warmup_transitions = 0
        warmup_required = app_config.training.learning_starts
        with metrics_path.open(mode, encoding="utf-8") as metrics:
            if resumed_from is not None:
                _write_metric(
                    metrics,
                    {
                        "type": "resume_boundary",
                        "status": "explicit_warm_restart",
                        "step": step,
                        "episode": episode_count,
                        "checkpoint": resumed_from,
                        "warmup_transitions": 0,
                        "warmup_required": warmup_required,
                    },
                )
            while step < target_steps:
                warmup_active = warmup_transitions < warmup_required
                epsilon = epsilon_after_warmup(
                    step,
                    app_config.training.learning_starts,
                    epsilon_schedule,
                )
                if warmup_active:
                    # Initial and resumed replay warm-up is pure random
                    # collection, not a policy call with epsilon=1.
                    action = int(env.action_space.sample())
                else:
                    state_tensor = torch.as_tensor(observation, dtype=torch.uint8).to(
                        resolved_device
                    )
                    with torch.no_grad():
                        q_values = online_network(state_tensor.unsqueeze(0))[0]
                    action = select_action(q_values, epsilon, rng=exploration_rng)
                next_observation, reward, terminated, truncated, _ = env.step(action)
                next_observation = np.asarray(next_observation)
                replay.add(
                    observation,
                    action,
                    float(reward),
                    next_observation,
                    bool(terminated),
                    bool(truncated),
                )
                warmup_transitions += 1
                observation = next_observation
                step += 1
                episode_reward += float(reward)
                episode_length += 1

                loss_value: float | None = None
                if (
                    warmup_transitions >= warmup_required
                    and step % app_config.training.train_frequency == 0
                    and replay.can_sample(app_config.training.batch_size)
                ):
                    batch = replay.sample(
                        app_config.training.batch_size,
                        device=resolved_device,
                    )
                    online_q = online_network(batch.observations)
                    selected_q = gather_action_q_values(online_q, batch.actions)
                    with torch.no_grad():
                        next_q = target_network(batch.next_observations)
                        targets = compute_bellman_targets(
                            batch.rewards,
                            next_q,
                            batch.terminated,
                            app_config.training.gamma,
                        )
                    loss = huber_td_loss(selected_q, targets)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    clip_grad_norm_(online_network.parameters(), app_config.training.max_grad_norm)
                    optimizer.step()
                    updates += 1
                    loss_value = float(loss.detach().cpu())
                    _write_metric(
                        metrics,
                        {
                            "type": "update",
                            "step": step,
                            "epsilon": epsilon,
                            "loss": loss_value,
                            "replay_size": len(replay),
                        },
                    )

                if step % app_config.training.target_update_frequency == 0:
                    target_network.load_state_dict(online_network.state_dict())

                if terminated or truncated:
                    episode_count += 1
                    _write_metric(
                        metrics,
                        {
                            "type": "episode",
                            "step": step,
                            "episode": episode_count,
                            "reward": episode_reward,
                            "length": episode_length,
                            "terminated": bool(terminated),
                            "truncated": bool(truncated),
                        },
                    )
                    observation, _ = env.reset()
                    observation = np.asarray(observation)
                    episode_reward = 0.0
                    episode_length = 0

                if step % app_config.training.checkpoint_frequency == 0:
                    last_checkpoint = _checkpoint(
                        run_path / f"checkpoint-{step:09d}.pt",
                        step=step,
                        config=app_config,
                        online_network=online_network,
                        target_network=target_network,
                        optimizer=optimizer,
                        exploration_rng=exploration_rng,
                        updates=updates,
                        replay_size=len(replay),
                        episode_count=episode_count,
                        status="running",
                        configured_total_steps=configured_total_steps,
                        target_steps=target_steps,
                    )
                    _write_metric(
                        metrics,
                        {
                            "type": "checkpoint",
                            "step": step,
                            "path": _metric_path(last_checkpoint, run_path),
                        },
                    )

            stop_status = "complete" if step >= configured_total_steps else "bounded_stop"
            last_checkpoint = _checkpoint(
                checkpoint_path,
                step=step,
                config=app_config,
                online_network=online_network,
                target_network=target_network,
                optimizer=optimizer,
                exploration_rng=exploration_rng,
                updates=updates,
                replay_size=len(replay),
                episode_count=episode_count,
                status=stop_status,
                configured_total_steps=configured_total_steps,
                target_steps=target_steps,
            )
            _write_metric(
                metrics,
                {
                    "type": stop_status,
                    "status": stop_status,
                    "step": step,
                    "updates": updates,
                    "episodes": episode_count,
                    "configured_total_steps": configured_total_steps,
                    "target_steps": target_steps,
                    "path": _metric_path(last_checkpoint, run_path),
                },
            )
        return TrainingResult(
            steps=step,
            updates=updates,
            episodes=episode_count,
            checkpoint_path=last_checkpoint,
            metrics_path=metrics_path,
            device=str(resolved_device),
            status=stop_status,
        )
    finally:
        env.close()
