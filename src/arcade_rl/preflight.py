"""Non-training dependency and environment preflight."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import AppConfig, load_config
from .env import make_env
from .runtime import resolve_device, version_manifest


def run_preflight(
    config: AppConfig | str,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Inspect versions, device, action space, and one reset/step without training."""

    app_config = config if isinstance(config, AppConfig) else load_config(config)
    app_config.validate()
    check_seed = app_config.training.seed if seed is None else seed
    env = make_env(app_config.environment, training=False, seed=check_seed)
    try:
        observation, reset_info = env.reset(seed=check_seed)
        observation = np.asarray(observation)
        action = int(env.action_space.sample())
        next_observation, reward, terminated, truncated, step_info = env.step(action)
        next_observation = np.asarray(next_observation)
        action_space: dict[str, Any] = {
            "type": type(env.action_space).__name__,
            "n": int(env.action_space.n) if hasattr(env.action_space, "n") else None,
        }
        observation_space = {
            "shape": list(env.observation_space.shape or ()),
            "dtype": str(env.observation_space.dtype),
        }
        return {
            "versions": version_manifest(),
            "device": str(resolve_device()),
            "env_id": app_config.environment.env_id,
            "action_space": action_space,
            "observation_space": observation_space,
            "reset": {
                "shape": list(observation.shape),
                "dtype": str(observation.dtype),
                "info_keys": sorted(reset_info),
            },
            "step": {
                "action": action,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "shape": list(next_observation.shape),
                "dtype": str(next_observation.dtype),
                "info_keys": sorted(step_info),
            },
        }
    finally:
        env.close()
