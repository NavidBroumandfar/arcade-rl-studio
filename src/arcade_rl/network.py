"""Nature-style convolutional Q-network used by the baseline."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class NatureCNN(nn.Module):
    """The three-convolution architecture from the original DQN baseline.

    ``observation_shape`` is expected in channel-first order, as produced by
    ``FrameStackObservation`` after ``AtariPreprocessing``: ``(C, H, W)``.
    The flattened feature width is derived from the supplied shape rather than
    hard-coded, while the action count is obtained from the environment.
    """

    def __init__(self, observation_shape: Sequence[int], action_count: int) -> None:
        super().__init__()
        shape = tuple(int(value) for value in observation_shape)
        if len(shape) != 3 or any(value < 1 for value in shape):
            raise ValueError("observation_shape must contain positive (C, H, W) values")
        if action_count < 1:
            raise ValueError("action_count must be positive")
        self.observation_shape = shape
        self.action_count = int(action_count)
        channels, _, _ = shape
        self.features = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            feature_width = int(self.features(torch.zeros(1, *shape)).flatten(1).shape[1])
        self.head = nn.Sequential(
            nn.Linear(feature_width, 512),
            nn.ReLU(),
            nn.Linear(512, self.action_count),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Return Q-values for raw uint8 Atari pixels.

        Keeping the input contract explicit avoids inspecting tensor values on
        every forward pass.  In particular, a value reduction here would
        force a device synchronization on MPS.  Replay and environment
        observations are therefore passed as raw ``uint8`` pixels and
        normalized after transfer to the model device.
        """

        if not isinstance(observations, torch.Tensor):
            observations = torch.as_tensor(observations)
        if observations.ndim == 3:
            observations = observations.unsqueeze(0)
        if observations.ndim != 4:
            raise ValueError("observations must have shape (B, C, H, W) or (C, H, W)")
        if observations.dtype != torch.uint8:
            raise TypeError("NatureCNN expects raw uint8 observations")
        observations = observations.to(dtype=torch.float32)
        observations = observations / 255.0
        return self.head(self.features(observations).flatten(1))


QNetwork = NatureCNN
DQN = NatureCNN
