"""Small, framework-free DQN update primitives."""

from __future__ import annotations

import torch
from torch import nn


def compute_bellman_targets(
    rewards: torch.Tensor,
    next_q_values: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
    *,
    truncated: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute one-step Q-learning targets.

    ``terminated`` is deliberately the only boundary mask.  A Gymnasium
    truncation still resets the environment but remains bootstrap-able.
    """

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1")
    next_q_values = torch.as_tensor(next_q_values)
    rewards = torch.as_tensor(rewards, device=next_q_values.device)
    terminated = torch.as_tensor(terminated, device=next_q_values.device, dtype=torch.bool)
    # ``truncated`` is accepted to make the reset/bootstrap distinction
    # explicit at call sites, but is intentionally not part of the mask.
    del truncated
    if next_q_values.ndim == 2:
        next_values = next_q_values.max(dim=1).values
    elif next_q_values.ndim == 1:
        next_values = next_q_values
    else:
        raise ValueError("next_q_values must have shape (B, A) or (B,)")
    rewards = rewards.to(dtype=next_values.dtype)
    terminated = terminated.reshape(-1).to(dtype=next_values.dtype)
    if rewards.numel() != next_values.numel() or terminated.numel() != next_values.numel():
        raise ValueError("rewards, next_q_values, and terminated must share batch size")
    return rewards.reshape(-1) + float(gamma) * (1.0 - terminated) * next_values.reshape(-1)


def huber_td_loss(
    predicted_q_values: torch.Tensor,
    targets: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Return the Huber loss used for the TD error."""

    return nn.functional.smooth_l1_loss(predicted_q_values, targets.detach(), reduction=reduction)


def gather_action_q_values(q_values: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Gather the online value for each sampled action."""

    if q_values.ndim != 2:
        raise ValueError("q_values must have shape (B, A)")
    actions = actions.to(device=q_values.device, dtype=torch.long).reshape(-1, 1)
    if actions.shape[0] != q_values.shape[0]:
        raise ValueError("actions and q_values must share batch size")
    return q_values.gather(1, actions).squeeze(1)


def sync_target_network(online_network: nn.Module, target_network: nn.Module) -> None:
    """Copy online parameters into the target network."""

    target_network.load_state_dict(online_network.state_dict())


hard_update = sync_target_network
bellman_targets = compute_bellman_targets
