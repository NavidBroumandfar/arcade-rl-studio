"""Exploration schedules and epsilon-greedy action selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class EpsilonSchedule:
    """Linearly decay epsilon from ``start`` to ``end`` over fixed steps."""

    start: float = 1.0
    end: float = 0.1
    decay_steps: int = 250_000

    def __post_init__(self) -> None:
        if not 0.0 <= self.end <= 1.0 or not 0.0 <= self.start <= 1.0:
            raise ValueError("epsilon values must be between 0 and 1")
        if self.start < self.end:
            raise ValueError("start must be >= end")
        if self.decay_steps < 1:
            raise ValueError("decay_steps must be positive")

    def value(self, step: int) -> float:
        """Return epsilon at a non-negative environment step."""

        if step <= 0:
            return self.start
        fraction = min(float(step) / self.decay_steps, 1.0)
        return self.start + fraction * (self.end - self.start)

    __call__ = value


def epsilon_by_step(
    step: int,
    *,
    start: float = 1.0,
    end: float = 0.1,
    decay_steps: int = 250_000,
) -> float:
    """Functional convenience wrapper around :class:`EpsilonSchedule`."""

    return EpsilonSchedule(start=start, end=end, decay_steps=decay_steps).value(step)


def epsilon_after_warmup(
    step: int,
    learning_starts: int,
    schedule: EpsilonSchedule,
) -> float:
    """Return epsilon with annealing anchored after initial replay warm-up.

    ``step`` is the global environment-transition counter.  A resumed run
    preserves that counter, so epsilon progress remains reproducible even
    though replay is deliberately rebuilt from fresh transitions.
    """

    if learning_starts < 0:
        raise ValueError("learning_starts must be non-negative")
    return schedule.value(max(0, int(step) - learning_starts))


def _rng_random(rng: Any | None) -> float:
    return float(rng.random()) if rng is not None else float(np.random.random())


def _rng_integer(rng: Any | None, action_count: int) -> int:
    if rng is None:
        return int(np.random.randint(action_count))
    if hasattr(rng, "integers"):
        return int(rng.integers(action_count))
    return int(rng.randrange(action_count))


def epsilon_greedy_action(
    q_values: torch.Tensor | np.ndarray,
    epsilon: float,
    *,
    rng: Any | None = None,
) -> int:
    """Choose a random action with probability epsilon, otherwise argmax Q."""

    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")
    values = torch.as_tensor(q_values)
    if values.ndim == 2:
        if values.shape[0] != 1:
            raise ValueError("q_values may have one batch row when 2-dimensional")
        values = values[0]
    if values.ndim != 1 or values.shape[0] < 1:
        raise ValueError("q_values must contain one action-value vector")
    action_count = int(values.shape[0])
    if _rng_random(rng) < epsilon:
        return _rng_integer(rng, action_count)
    return int(torch.argmax(values.detach()).item())


def select_action(
    q_values: torch.Tensor | np.ndarray,
    epsilon: float,
    *,
    rng: Any | None = None,
) -> int:
    """Alias used by the training loop and focused tests."""

    return epsilon_greedy_action(q_values, epsilon, rng=rng)
