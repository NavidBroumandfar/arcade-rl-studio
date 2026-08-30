"""Small orchestration contracts that keep the first DQN backend replaceable."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EnvironmentAdapter(Protocol):
    """Create one configured environment without coupling orchestration to Gymnasium."""

    name: str

    def create(
        self,
        config: Any,
        *,
        training: bool = False,
        seed: int | None = None,
        render_mode: str | None = None,
    ) -> Any: ...


@runtime_checkable
class Policy(Protocol):
    """Minimal inference seam for a future registered policy backend."""

    algorithm: str

    def act(self, observation: Any) -> int: ...


@runtime_checkable
class Agent(Policy, Protocol):
    """Training-capable policy seam; the validated DQN loop remains functional."""

    def observe(self, transition: Mapping[str, Any]) -> None: ...

    def update(self) -> Mapping[str, float]: ...


__all__ = ["Agent", "EnvironmentAdapter", "Policy"]
