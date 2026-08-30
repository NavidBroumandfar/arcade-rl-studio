"""ArcadeRL Studio: local-first reinforcement-learning experiment infrastructure."""

from .config import (
    AppConfig,
    Config,
    EnvironmentConfig,
    EvaluationConfig,
    TrainingConfig,
    load_config,
)
from .dqn import (
    bellman_targets,
    compute_bellman_targets,
    huber_td_loss,
    sync_target_network,
)
from .network import DQN, NatureCNN, QNetwork
from .replay import ReplayBatch, ReplayBuffer
from .schedules import EpsilonSchedule, epsilon_after_warmup, epsilon_greedy_action, select_action
from .version import __version__

__all__ = [
    "AppConfig",
    "Config",
    "EnvironmentConfig",
    "EvaluationConfig",
    "TrainingConfig",
    "load_config",
    "NatureCNN",
    "QNetwork",
    "DQN",
    "ReplayBatch",
    "ReplayBuffer",
    "EpsilonSchedule",
    "epsilon_after_warmup",
    "epsilon_greedy_action",
    "select_action",
    "compute_bellman_targets",
    "bellman_targets",
    "huber_td_loss",
    "sync_target_network",
    "__version__",
]
