"""Stable product protocol identities shared across runtime boundaries."""

from __future__ import annotations

CHECKPOINT_EVALUATION_PROTOCOL = "greedy-checkpoint-10-seed-v1"
CHECKPOINT_EVALUATION_SEEDS = tuple(range(1000, 1010))

__all__ = ["CHECKPOINT_EVALUATION_PROTOCOL", "CHECKPOINT_EVALUATION_SEEDS"]
