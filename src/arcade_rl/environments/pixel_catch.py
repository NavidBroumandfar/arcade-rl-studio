"""A deterministic, dependency-free pixel control environment.

``ArcadeRL/PixelCatch-v0`` is intentionally small enough to run in the local
smoke pipeline while retaining the same observation contract as the Pong
adapter: four stacked 84x84 grayscale frames, represented as raw ``uint8``
pixels.  The environment also exposes the current RGB frame for truthful
playback and preflight checks.

The task is a bounded catching game.  A bright target falls from the top of
the frame and the agent moves a paddle at the bottom with three discrete
actions.  Every episode lasts a fixed number of steps; a target crossing the
paddle is scored as +1 when caught and -1 otherwise.  There is no external
asset, emulator, or random process beyond Gymnasium's seeded generator.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

PIXEL_CATCH_ENV_ID = "ArcadeRL/PixelCatch-v0"
PIXEL_CATCH_ACTION_COUNT = 3
PIXEL_CATCH_EPISODE_STEPS = 128
_WIDTH = 84
_HEIGHT = 84
_PADDLE_WIDTH = 14
_PADDLE_Y = 76
_TARGET_SIZE = 4
_TARGET_START_Y = 7
_TARGET_SPEED = 3


class PixelCatchEnv(gym.Env[np.ndarray, int]):
    """Seeded pixel task with a fixed observation/action interface."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, *, render_mode: str | None = None) -> None:
        if render_mode not in {None, "rgb_array"}:
            raise ValueError("PixelCatchEnv supports only render_mode='rgb_array' or None")
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(PIXEL_CATCH_ACTION_COUNT)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(4, _HEIGHT, _WIDTH),
            dtype=np.uint8,
        )
        self._stack = np.zeros(self.observation_space.shape, dtype=np.uint8)
        self._rgb = np.zeros((_HEIGHT, _WIDTH, 3), dtype=np.uint8)
        self._step_count = 0
        self._paddle_x = (_WIDTH - _PADDLE_WIDTH) // 2
        self._target_x = _WIDTH // 2
        self._target_y = _TARGET_START_Y
        self._terminated = False
        self._truncated = False

    @property
    def episode_steps(self) -> int:
        """The fixed maximum length used by this adapter."""

        return PIXEL_CATCH_EPISODE_STEPS

    def _draw_rgb(self) -> np.ndarray:
        frame = np.zeros((_HEIGHT, _WIDTH, 3), dtype=np.uint8)
        # A quiet dark-blue playfield makes the two game elements visible in
        # browser playback without depending on a spritesheet or font asset.
        frame[:, :, :] = (9, 18, 32)
        frame[_PADDLE_Y : _PADDLE_Y + 3, self._paddle_x : self._paddle_x + _PADDLE_WIDTH] = (
            62,
            216,
            192,
        )
        top = max(0, min(_HEIGHT - _TARGET_SIZE, int(self._target_y)))
        left = max(0, min(_WIDTH - _TARGET_SIZE, int(self._target_x)))
        frame[top : top + _TARGET_SIZE, left : left + _TARGET_SIZE] = (255, 185, 74)
        # A one-pixel baseline makes the bounded arena legible in a raw frame.
        frame[_PADDLE_Y + 4, :] = (27, 54, 73)
        return frame

    def _observation(self) -> np.ndarray:
        self._rgb = self._draw_rgb()
        # Keep the learning stream grayscale, exactly as the Atari adapter
        # does, while preserving raw uint8 pixels and the explicit stack axis.
        grayscale = np.max(self._rgb, axis=2).astype(np.uint8, copy=False)
        self._stack[:-1] = self._stack[1:]
        self._stack[-1] = grayscale
        return self._stack.copy()

    def _reset_target(self) -> None:
        # The target lane comes from Gymnasium's seeded ``np_random``.  The
        # bounds leave enough room for the square target at either edge.
        self._target_x = int(self.np_random.integers(2, _WIDTH - _TARGET_SIZE - 1))
        self._target_y = _TARGET_START_Y

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        self._step_count = 0
        self._paddle_x = (_WIDTH - _PADDLE_WIDTH) // 2
        self._terminated = False
        self._truncated = False
        self._reset_target()
        self._rgb = self._draw_rgb()
        grayscale = np.max(self._rgb, axis=2).astype(np.uint8, copy=False)
        self._stack[...] = grayscale
        return self._stack.copy(), {
            "environment": PIXEL_CATCH_ENV_ID,
            "seed": seed,
            "episode_steps": PIXEL_CATCH_EPISODE_STEPS,
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._terminated or self._truncated:
            raise RuntimeError("step() called after PixelCatch episode ended; call reset()")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid PixelCatch action: {action!r}")

        action_value = int(action)
        if action_value == 0:
            self._paddle_x = max(0, self._paddle_x - 4)
        elif action_value == 2:
            self._paddle_x = min(_WIDTH - _PADDLE_WIDTH, self._paddle_x + 4)

        self._step_count += 1
        self._target_y += _TARGET_SPEED
        reward = 0.0
        caught = False
        missed = False
        if self._target_y + _TARGET_SIZE >= _PADDLE_Y:
            target_center = self._target_x + (_TARGET_SIZE // 2)
            paddle_center = self._paddle_x + (_PADDLE_WIDTH // 2)
            caught = abs(target_center - paddle_center) <= (_PADDLE_WIDTH // 2)
            reward = 1.0 if caught else -1.0
            missed = not caught
            self._reset_target()

        self._truncated = self._step_count >= PIXEL_CATCH_EPISODE_STEPS
        observation = self._observation()
        info = {
            "environment": PIXEL_CATCH_ENV_ID,
            "step": self._step_count,
            "caught": caught,
            "missed": missed,
            "episode_steps": PIXEL_CATCH_EPISODE_STEPS,
        }
        return observation, reward, self._terminated, self._truncated, info

    def render(self) -> np.ndarray:
        """Return the current genuine HxWx3 RGB frame."""

        self._rgb = self._draw_rgb()
        return self._rgb.copy()

    def close(self) -> None:
        return None


__all__ = [
    "PIXEL_CATCH_ACTION_COUNT",
    "PIXEL_CATCH_ENV_ID",
    "PIXEL_CATCH_EPISODE_STEPS",
    "PixelCatchEnv",
]
