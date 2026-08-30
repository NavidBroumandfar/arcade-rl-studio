"""Construction of explicitly registered, preprocessed Atari environments."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

from .config import EnvironmentConfig
from .contracts import EnvironmentAdapter
from .environments import PixelCatchEnv
from .environments.pixel_catch import PIXEL_CATCH_ENV_ID


def register_ale() -> None:
    """Register ALE environments explicitly before asking Gymnasium to make one."""

    # Importing ale_py is intentional: Gymnasium 1.x no longer guarantees that
    # the ALE namespace is registered as a side effect of importing gymnasium.
    import ale_py

    gym.register_envs(ale_py)


class RewardClipWrapper(gym.RewardWrapper):
    """Clip scalar Atari rewards to their sign for the training stream."""

    def reward(self, reward: float) -> float:
        return float(np.sign(reward))


def _make_gymnasium_atari_env(
    config: EnvironmentConfig,
    *,
    training: bool = False,
    seed: int | None = None,
    render_mode: str | None = None,
) -> gym.Env:
    """Build one configured Atari environment with one explicit frame-skip layer.

    The base ALE environment is forced to ``frameskip=1``.  The Atari wrapper
    then performs the configured skip, max-pooling, grayscale conversion, and
    resize.  This avoids accidentally applying frame skipping twice.
    """

    config.validate()
    register_ale()
    make_kwargs: dict[str, Any] = {
        "frameskip": 1,
        "repeat_action_probability": config.repeat_action_probability,
        "full_action_space": False,
    }
    if render_mode is not None:
        make_kwargs["render_mode"] = render_mode
    env = gym.make(config.env_id, **make_kwargs)
    env = AtariPreprocessing(
        env,
        noop_max=config.noop_max,
        frame_skip=config.frame_skip,
        screen_size=config.screen_size,
        terminal_on_life_loss=config.terminal_on_life_loss,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=False,
    )
    env = FrameStackObservation(env, stack_size=config.frame_stack)
    if training and config.clip_reward:
        env = RewardClipWrapper(env)
    if seed is not None:
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    return env


class GymnasiumAtariEnvironmentAdapter:
    """Current environment backend behind the product-level adapter seam."""

    name = "gymnasium-atari-v1"

    def create(
        self,
        config: EnvironmentConfig,
        *,
        training: bool = False,
        seed: int | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        return _make_gymnasium_atari_env(
            config,
            training=training,
            seed=seed,
            render_mode=render_mode,
        )


class PixelCatchEnvironmentAdapter:
    """Dependency-free pixel task behind the same product adapter seam."""

    name = "arcade-rl-pixel-catch-v1"

    def create(
        self,
        config: EnvironmentConfig,
        *,
        training: bool = False,
        seed: int | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        del training
        config.validate()
        if config.env_id != PIXEL_CATCH_ENV_ID:
            raise ValueError(f"PixelCatchEnvironmentAdapter only supports {PIXEL_CATCH_ENV_ID!r}")
        env = PixelCatchEnv(render_mode=render_mode)
        if seed is not None:
            env.action_space.seed(seed)
            env.observation_space.seed(seed)
        return env


PIXEL_CATCH_ENVIRONMENT_ADAPTER = PixelCatchEnvironmentAdapter()


DEFAULT_ENVIRONMENT_ADAPTER: EnvironmentAdapter = GymnasiumAtariEnvironmentAdapter()


def make_env(
    config: EnvironmentConfig,
    *,
    training: bool = False,
    seed: int | None = None,
    render_mode: str | None = None,
    adapter: EnvironmentAdapter | None = None,
) -> gym.Env:
    """Create an environment through the replaceable orchestration adapter."""

    selected = adapter
    if selected is None:
        selected = (
            PIXEL_CATCH_ENVIRONMENT_ADAPTER
            if config.env_id == PIXEL_CATCH_ENV_ID
            else DEFAULT_ENVIRONMENT_ADAPTER
        )
    return selected.create(
        config,
        training=training,
        seed=seed,
        render_mode=render_mode,
    )


def reset_env(env: gym.Env, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Reset and normalize the two-value Gymnasium reset result."""

    observation, info = env.reset(seed=seed)
    return np.asarray(observation), info
