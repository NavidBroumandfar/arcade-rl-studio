import numpy as np
import pytest

from arcade_rl.config import load_config
from arcade_rl.env import make_env


@pytest.mark.integration
def test_pong_environment_reset_and_step() -> None:
    config = load_config("configs/pong_baseline.toml")
    env = make_env(config.environment, training=False, seed=42)
    try:
        observation, _ = env.reset(seed=42)
        assert observation.shape == (config.environment.frame_stack, 84, 84)
        assert observation.dtype == np.uint8
        assert hasattr(env.action_space, "n")
        next_observation, reward, terminated, truncated, _ = env.step(0)
        assert next_observation.shape == observation.shape
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()
