"""Typed loading and validation for the versioned project configuration."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a project TOML file is malformed or out of bounds."""


@dataclass(frozen=True, slots=True)
class EnvironmentConfig:
    """Atari preprocessing and environment parameters."""

    env_id: str = "ALE/Pong-v5"
    frame_skip: int = 4
    frame_stack: int = 4
    screen_size: int = 84
    noop_max: int = 30
    repeat_action_probability: float = 0.0
    terminal_on_life_loss: bool = False
    clip_reward: bool = True

    def validate(self) -> None:
        if not isinstance(self.env_id, str) or not self.env_id:
            raise ConfigError("environment.env_id must not be empty")
        for field_name in ("frame_skip", "frame_stack", "screen_size", "noop_max"):
            if not isinstance(getattr(self, field_name), int) or isinstance(
                getattr(self, field_name), bool
            ):
                raise ConfigError(f"environment.{field_name} must be an integer")
        if not isinstance(self.repeat_action_probability, (int, float)) or isinstance(
            self.repeat_action_probability, bool
        ):
            raise ConfigError(
                "environment.repeat_action_probability must be a number between 0 and 1"
            )
        if self.frame_skip < 1:
            raise ConfigError("environment.frame_skip must be at least 1")
        if self.frame_stack < 1:
            raise ConfigError("environment.frame_stack must be at least 1")
        if self.screen_size < 1:
            raise ConfigError("environment.screen_size must be at least 1")
        if self.noop_max < 0:
            raise ConfigError("environment.noop_max must be non-negative")
        if not 0.0 <= self.repeat_action_probability <= 1.0:
            raise ConfigError("environment.repeat_action_probability must be between 0 and 1")
        if not isinstance(self.terminal_on_life_loss, bool):
            raise ConfigError("environment.terminal_on_life_loss must be boolean")
        if not isinstance(self.clip_reward, bool):
            raise ConfigError("environment.clip_reward must be boolean")
        if self.env_id == "ArcadeRL/PixelCatch-v0":
            unsupported = {
                "frame_skip": self.frame_skip != 1,
                "frame_stack": self.frame_stack != 4,
                "screen_size": self.screen_size != 84,
                "noop_max": self.noop_max != 0,
                "repeat_action_probability": self.repeat_action_probability != 0.0,
                "terminal_on_life_loss": self.terminal_on_life_loss is not False,
                "clip_reward": self.clip_reward is not True,
            }
            invalid = sorted(field for field, present in unsupported.items() if present)
            if invalid:
                raise ConfigError(
                    "ArcadeRL/PixelCatch-v0 does not support Atari preprocessing setting(s): "
                    + ", ".join(invalid)
                )


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """DQN optimization and experiment parameters."""

    seed: int = 42
    total_steps: int = 1_000_000
    learning_starts: int = 20_000
    train_frequency: int = 4
    batch_size: int = 32
    gamma: float = 0.99
    learning_rate: float = 1e-4
    replay_capacity: int = 50_000
    target_update_frequency: int = 10_000
    checkpoint_frequency: int = 50_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.1
    epsilon_decay_steps: int = 250_000
    max_grad_norm: float = 10.0

    def validate(self) -> None:
        for field_name in (
            "seed",
            "total_steps",
            "learning_starts",
            "train_frequency",
            "batch_size",
            "replay_capacity",
            "target_update_frequency",
            "checkpoint_frequency",
            "epsilon_decay_steps",
        ):
            if not isinstance(getattr(self, field_name), int) or isinstance(
                getattr(self, field_name), bool
            ):
                raise ConfigError(f"training.{field_name} must be an integer")
        for field_name in (
            "gamma",
            "learning_rate",
            "epsilon_start",
            "epsilon_end",
            "max_grad_norm",
        ):
            if not isinstance(getattr(self, field_name), (int, float)) or isinstance(
                getattr(self, field_name), bool
            ):
                raise ConfigError(f"training.{field_name} must be a number")
        if self.total_steps < 1:
            raise ConfigError("training.total_steps must be at least 1")
        if self.learning_starts < 0:
            raise ConfigError("training.learning_starts must be non-negative")
        if self.train_frequency < 1:
            raise ConfigError("training.train_frequency must be at least 1")
        if self.batch_size < 1:
            raise ConfigError("training.batch_size must be at least 1")
        if self.replay_capacity < self.batch_size:
            raise ConfigError("training.replay_capacity must be >= batch_size")
        if self.target_update_frequency < 1:
            raise ConfigError("training.target_update_frequency must be at least 1")
        if self.checkpoint_frequency < 1:
            raise ConfigError("training.checkpoint_frequency must be at least 1")
        if not 0.0 < self.gamma <= 1.0:
            raise ConfigError("training.gamma must be in (0, 1]")
        if self.learning_rate <= 0.0:
            raise ConfigError("training.learning_rate must be positive")
        if not 0.0 <= self.epsilon_end <= 1.0:
            raise ConfigError("training.epsilon_end must be between 0 and 1")
        if not 0.0 <= self.epsilon_start <= 1.0:
            raise ConfigError("training.epsilon_start must be between 0 and 1")
        if self.epsilon_start < self.epsilon_end:
            raise ConfigError("training.epsilon_start must be >= epsilon_end")
        if self.epsilon_decay_steps < 1:
            raise ConfigError("training.epsilon_decay_steps must be at least 1")
        if self.max_grad_norm <= 0.0:
            raise ConfigError("training.max_grad_norm must be positive")


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Evaluation parameters."""

    episodes: int = 10
    epsilon: float = 0.0
    seed: int = 1_000

    def validate(self) -> None:
        if not isinstance(self.episodes, int) or isinstance(self.episodes, bool):
            raise ConfigError("evaluation.episodes must be an integer")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ConfigError("evaluation.seed must be an integer")
        if not isinstance(self.epsilon, (int, float)) or isinstance(self.epsilon, bool):
            raise ConfigError("evaluation.epsilon must be a number")
        if self.episodes < 1:
            raise ConfigError("evaluation.episodes must be at least 1")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ConfigError("evaluation.epsilon must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Complete validated application configuration."""

    environment: EnvironmentConfig = EnvironmentConfig()
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()

    def validate(self) -> None:
        self.environment.validate()
        self.training.validate()
        self.evaluation.validate()

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return a JSON/TOML-friendly representation."""

        return asdict(self)


Config = AppConfig

_SECTION_TYPES = {
    "environment": (EnvironmentConfig, set(EnvironmentConfig.__dataclass_fields__)),
    "training": (TrainingConfig, set(TrainingConfig.__dataclass_fields__)),
    "evaluation": (EvaluationConfig, set(EvaluationConfig.__dataclass_fields__)),
}


def _build_section(name: str, values: Mapping[str, Any]) -> Any:
    try:
        section_type, allowed = _SECTION_TYPES[name]
    except KeyError as exc:
        raise ConfigError(f"unknown configuration section: {name}") from exc
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ConfigError(f"unknown keys in [{name}]: {', '.join(unknown)}")
    try:
        section = section_type(**dict(values))
    except TypeError as exc:
        raise ConfigError(f"invalid [{name}] configuration: {exc}") from exc
    section.validate()
    return section


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a project TOML file using the standard library parser."""

    config_path = Path(path)
    try:
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {config_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be a TOML table")
    unknown_sections = sorted(set(raw) - set(_SECTION_TYPES))
    if unknown_sections:
        raise ConfigError(f"unknown configuration sections: {', '.join(unknown_sections)}")
    sections = {name: _build_section(name, raw.get(name, {})) for name in _SECTION_TYPES}
    config = AppConfig(**sections)
    config.validate()
    return config
