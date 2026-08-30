from pathlib import Path

import pytest

from arcade_rl.config import ConfigError, EnvironmentConfig, load_config


def test_baseline_config_loads_and_is_typed() -> None:
    config = load_config(Path("configs/pong_baseline.toml"))
    assert config.environment.env_id == "ALE/Pong-v5"
    assert config.environment.frame_skip == 4
    assert config.training.batch_size == 32
    assert config.evaluation.epsilon == 0.0
    assert config.to_dict()["environment"]["frame_stack"] == 4


def test_environment_validation_rejects_invalid_probability() -> None:
    with pytest.raises(ConfigError, match="repeat_action_probability"):
        EnvironmentConfig(repeat_action_probability=1.1).validate()


def test_loader_rejects_unknown_key(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.toml"
    config_path.write_text("[environment]\nnot_a_setting = 1\n")
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(config_path)
