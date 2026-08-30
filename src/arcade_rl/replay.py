"""Uniform, preallocated uint8 experience replay."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    """A sampled minibatch ready for a PyTorch update."""

    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor

    @property
    def dones(self) -> torch.Tensor:
        """Return the episode-boundary flag for convenience.

        Bellman targets must use ``terminated`` instead; a time-limit
        truncation is a reset condition but does not remove bootstrap value.
        """

        return self.terminated | self.truncated

    def __iter__(self) -> Iterator[torch.Tensor]:
        """Allow tuple-style unpacking without hiding named fields."""

        yield self.observations
        yield self.actions
        yield self.rewards
        yield self.next_observations
        yield self.terminated
        yield self.truncated


class ReplayBuffer:
    """A fixed-size uniform replay buffer backed by NumPy arrays."""

    def __init__(
        self,
        capacity: int,
        observation_shape: tuple[int, ...] | list[int],
        *,
        seed: int | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        shape = tuple(int(value) for value in observation_shape)
        if not shape or any(value < 1 for value in shape):
            raise ValueError("observation_shape must contain positive dimensions")
        self.capacity = int(capacity)
        self.observation_shape = shape
        self.observations = np.empty((self.capacity, *shape), dtype=np.uint8)
        self.next_observations = np.empty((self.capacity, *shape), dtype=np.uint8)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.terminated = np.empty(self.capacity, dtype=np.bool_)
        self.truncated = np.empty(self.capacity, dtype=np.bool_)
        self._position = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    @property
    def size(self) -> int:
        return self._size

    @property
    def position(self) -> int:
        return self._position

    def can_sample(self, batch_size: int) -> bool:
        return 1 <= batch_size <= self._size

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool = False,
    ) -> None:
        """Append one transition, overwriting the oldest when full."""

        observation_array = np.asarray(observation)
        next_observation_array = np.asarray(next_observation)
        if observation_array.shape != self.observation_shape:
            raise ValueError(
                f"observation shape {observation_array.shape} != {self.observation_shape}"
            )
        if next_observation_array.shape != self.observation_shape:
            raise ValueError(
                f"next_observation shape {next_observation_array.shape} != {self.observation_shape}"
            )
        index = self._position
        self.observations[index] = np.clip(observation_array, 0, 255).astype(np.uint8)
        self.next_observations[index] = np.clip(next_observation_array, 0, 255).astype(np.uint8)
        self.actions[index] = int(action)
        self.rewards[index] = float(reward)
        self.terminated[index] = bool(terminated)
        self.truncated[index] = bool(truncated)
        self._position = (self._position + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    append = add
    push = add

    def sample(self, batch_size: int, *, device: torch.device | str | None = None) -> ReplayBatch:
        """Sample uniformly without replacement as raw uint8 pixels.

        ``NatureCNN`` owns the single normalization boundary.  Returning raw
        pixels here keeps the network input contract explicit and avoids a
        second normalization path in the training loop.
        """

        if not self.can_sample(batch_size):
            raise ValueError(
                f"cannot sample batch_size={batch_size} from buffer of size {self._size}"
            )
        indices = self._rng.choice(self._size, size=batch_size, replace=False)
        target_device = torch.device(device) if device is not None else None
        observations = torch.as_tensor(self.observations[indices], dtype=torch.uint8)
        next_observations = torch.as_tensor(self.next_observations[indices], dtype=torch.uint8)
        return ReplayBatch(
            observations=observations.to(target_device),
            actions=torch.as_tensor(self.actions[indices], dtype=torch.int64).to(target_device),
            rewards=torch.as_tensor(self.rewards[indices], dtype=torch.float32).to(target_device),
            next_observations=next_observations.to(target_device),
            terminated=torch.as_tensor(self.terminated[indices], dtype=torch.bool).to(
                target_device
            ),
            truncated=torch.as_tensor(self.truncated[indices], dtype=torch.bool).to(target_device),
        )
