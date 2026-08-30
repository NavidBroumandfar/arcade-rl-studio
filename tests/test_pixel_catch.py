"""Focused contract and lifecycle checks for the second built-in adapter."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from arcade_rl.api.app import AppSettings, create_app
from arcade_rl.comparison import compare_checkpoint_evaluations
from arcade_rl.config import ConfigError, EnvironmentConfig, load_config
from arcade_rl.env import make_env
from arcade_rl.environments.pixel_catch import (
    PIXEL_CATCH_ACTION_COUNT,
    PIXEL_CATCH_ENV_ID,
    PIXEL_CATCH_EPISODE_STEPS,
)
from arcade_rl.jobs import JobManager
from arcade_rl.registry import Registry, RegistryError, sha256_file

ROOT = Path(__file__).parents[1]


def test_pixel_catch_is_seeded_raw_pixels_with_genuine_rgb_frames() -> None:
    config = load_config(ROOT / "configs" / "pixel_catch_smoke.toml")
    assert config.environment.env_id == PIXEL_CATCH_ENV_ID
    env = make_env(config.environment, seed=17, render_mode="rgb_array")
    try:
        first, first_info = env.reset(seed=17)
        first_rgb = env.render()
        actions = [0, 1, 2, 2, 0, 1, 2]
        first_trajectory = [env.step(action) for action in actions]
    finally:
        env.close()

    replay = make_env(config.environment, seed=17, render_mode="rgb_array")
    try:
        second, second_info = replay.reset(seed=17)
        second_trajectory = [replay.step(action) for action in actions]
    finally:
        replay.close()

    assert first.shape == (4, 84, 84)
    assert first.dtype == np.uint8
    assert env_action_count(config.environment) == PIXEL_CATCH_ACTION_COUNT
    assert first_rgb.shape == (84, 84, 3)
    assert first_rgb.dtype == np.uint8
    assert first_info["environment"] == PIXEL_CATCH_ENV_ID
    assert first_info["episode_steps"] == PIXEL_CATCH_EPISODE_STEPS
    assert first_info == second_info
    assert np.array_equal(first, second)
    for left, right in zip(first_trajectory, second_trajectory, strict=True):
        assert np.array_equal(left[0], right[0])
        assert left[1:] == right[1:]


def env_action_count(environment: EnvironmentConfig) -> int:
    env = make_env(environment, seed=1)
    try:
        return int(env.action_space.n)
    finally:
        env.close()


def test_pixel_catch_route_does_not_register_or_require_ale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(ROOT / "configs" / "pixel_catch_smoke.toml")

    def fail_if_called() -> None:
        raise AssertionError("PixelCatch must not register the ALE backend")

    monkeypatch.setattr("arcade_rl.env.register_ale", fail_if_called)
    env = make_env(config.environment, seed=3)
    try:
        observation, _ = env.reset(seed=3)
        assert observation.shape == (4, 84, 84)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("frame_skip", 2),
        ("frame_stack", 2),
        ("screen_size", 80),
        ("noop_max", 1),
        ("repeat_action_probability", 0.25),
        ("terminal_on_life_loss", True),
        ("clip_reward", False),
    ],
)
def test_pixel_catch_rejects_unsupported_atari_settings(field: str, value: object) -> None:
    values = {field: value}
    with pytest.raises(ConfigError, match="does not support Atari preprocessing"):
        EnvironmentConfig(env_id=PIXEL_CATCH_ENV_ID, **values).validate()


def test_pixel_catch_config_is_named_and_bounded() -> None:
    config = load_config(ROOT / "configs" / "pixel_catch_smoke.toml")
    assert config.training.total_steps == 256
    assert config.environment.frame_skip == 1
    assert config.environment.noop_max == 0
    assert config.evaluation.epsilon == 0.0


def test_pixel_catch_pipeline_is_exposed_as_a_named_dashboard_profile() -> None:
    markup = (ROOT / "src" / "arcade_rl" / "web" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert 'value="pixel_catch_pipeline"' in markup


def test_cross_environment_comparison_is_fail_closed() -> None:
    """PixelCatch and another adapter cannot share a protocol comparison."""

    digest = "a" * 64

    def side(suffix: str, environment: str) -> dict[str, dict[str, object]]:
        run_id = f"run-pixel-compare-{suffix}"
        checkpoint_id = f"checkpoint-pixel-compare-{suffix}"
        evaluation_id = f"evaluation-pixel-compare-{suffix}"
        artifact_id = f"artifact-pixel-compare-{suffix}"
        episodes = [
            {
                "episode": 1,
                "seed": 1000,
                "reward": 1.0,
                "length": 4,
                "terminated": True,
                "truncated": False,
            }
        ]
        return {
            "run": {
                "run_id": run_id,
                "status": "imported",
                "seed": 42,
                "env_id": environment,
                "spec": {},
            },
            "checkpoint": {
                "checkpoint_id": checkpoint_id,
                "run_id": run_id,
                "status": "imported",
                "training_complete": True,
            },
            "evaluation": {
                "evaluation_id": evaluation_id,
                "run_id": run_id,
                "checkpoint_id": checkpoint_id,
                "status": "imported",
                "policy": "checkpoint",
                "epsilon": 0.0,
                "env_id": environment,
                "config_digest": digest,
                "source_digest": digest,
                "episode_seeds": [1000],
                "episodes": episodes,
                "aggregate": {"mean_reward": 1.0},
                "reward_semantics": {"evaluation_reward_clipped": False},
                "device": "cpu",
                "runtime": {"python": "3.13"},
                "artifact_ids": [artifact_id],
            },
            "artifact": {
                "artifact_id": artifact_id,
                "run_id": run_id,
                "checkpoint_id": checkpoint_id,
                "evaluation_id": evaluation_id,
                "status": "imported",
                "immutable": True,
                "kind": "json",
                "role": "evaluation",
                "sha256": digest,
            },
        }

    left = side("left", PIXEL_CATCH_ENV_ID)
    right = side("right", "OtherAdapter-v0")

    class Records:
        def __init__(self) -> None:
            self.values = {
                **{
                    left["run"]["run_id"]: left["run"],
                    left["checkpoint"]["checkpoint_id"]: left["checkpoint"],
                    left["evaluation"]["evaluation_id"]: left["evaluation"],
                    left["artifact"]["artifact_id"]: left["artifact"],
                },
                **{
                    right["run"]["run_id"]: right["run"],
                    right["checkpoint"]["checkpoint_id"]: right["checkpoint"],
                    right["evaluation"]["evaluation_id"]: right["evaluation"],
                    right["artifact"]["artifact_id"]: right["artifact"],
                },
            }

        def get_evaluation(self, identifier: str) -> dict[str, object] | None:
            value = self.values.get(identifier)
            return value if value and "evaluation_id" in value else None

        def get_checkpoint(self, identifier: str) -> dict[str, object] | None:
            value = self.values.get(identifier)
            return value if value and "checkpoint_id" in value else None

        def get_run(self, identifier: str) -> dict[str, object] | None:
            value = self.values.get(identifier)
            return value if value and "run_id" in value else None

        def get_artifact(self, identifier: str) -> dict[str, object] | None:
            value = self.values.get(identifier)
            return value if value and "artifact_id" in value else None

    result = compare_checkpoint_evaluations(
        Records(),
        str(left["evaluation"]["evaluation_id"]),
        str(right["evaluation"]["evaluation_id"]),
    )
    assert result["matched"] is False
    assert result["mismatches"] == ["environment"]
    assert result["differences"] == [
        {"field": "environment", "left": PIXEL_CATCH_ENV_ID, "right": "OtherAdapter-v0"}
    ]
    assert "delta" not in result


@pytest.mark.integration
def test_pixel_catch_pipeline_registers_checkpoint_evaluation_and_playback(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    shutil.copy2(
        ROOT / "configs" / "pixel_catch_smoke.toml",
        config_dir / "pixel_catch_smoke.toml",
    )
    registry = Registry(tmp_path / "data" / "arcade_rl.sqlite3", project_root=tmp_path)
    jobs = JobManager(tmp_path, registry=registry)
    app = create_app(
        registry=registry,
        job_manager=jobs,
        settings=AppSettings(artifact_root=tmp_path),
    )

    def wait_for_job(client: TestClient, run_id: str) -> dict[str, object]:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            job = client.get(f"/api/jobs/{run_id}").json()["job"]
            if job["status"] in {"complete", "failed", "interrupted"}:
                return job
            time.sleep(0.1)
        pytest.fail(f"pixel-catch job {run_id} did not reach a terminal state")

    with TestClient(app) as client:
        started = client.post("/api/jobs", json={"profile": "pixel_catch_pipeline"})
        assert started.status_code == 202
        run_id = started.json()["job"]["run_id"]
        job = wait_for_job(client, run_id)
        assert job["status"] == "complete", job

        detail_response = client.get(f"/api/runs/{run_id}")
        assert detail_response.status_code == 200
        detail = detail_response.json()
        assert detail["run"]["status"] == "completed"
        assert detail["run"]["env_id"] == PIXEL_CATCH_ENV_ID
        assert detail["run"]["spec"]["environment"]["action"] == {
            "type": "Discrete",
            "n": PIXEL_CATCH_ACTION_COUNT,
        }
        assert len(detail["checkpoints"]) == 1
        assert len(detail["evaluations"]) == 1
        evaluation = detail["evaluations"][0]
        assert evaluation["env_id"] == PIXEL_CATCH_ENV_ID
        assert evaluation["epsilon"] == 0.0
        assert evaluation["episodes_requested"] == 1
        assert evaluation["episodes_completed"] == 1
        assert evaluation["episodes"][0]["truncated"] is True

        checkpoint = detail["checkpoints"][0]
        checkpoint_path = tmp_path / checkpoint["path"]
        assert checkpoint["sha256"] == sha256_file(checkpoint_path)
        model_id = f"{run_id}-model"
        manifest = client.get(f"/api/playback/{model_id}/manifest")
        assert manifest.status_code == 200
        manifest_payload = manifest.json()
        assert manifest_payload["environment"] == PIXEL_CATCH_ENV_ID
        assert manifest_payload["frame_count"] == 24
        assert manifest_payload["frames"][0]["width"] == 84
        assert manifest_payload["frames"][0]["height"] == 84
        frame = client.get(f"/api/playback/{model_id}/frame/0")
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/png"
        assert frame.content.startswith(b"\x89PNG")

        started_registered_evaluation = client.post(
            "/api/jobs",
            json={
                "profile": "checkpoint_evaluate",
                "checkpoint_id": checkpoint["checkpoint_id"],
            },
        )
        assert started_registered_evaluation.status_code == 202
        evaluation_run_id = started_registered_evaluation.json()["job"]["run_id"]
        registered_job = wait_for_job(client, evaluation_run_id)
        assert registered_job["status"] == "complete", registered_job

        registered_detail = client.get(f"/api/runs/{evaluation_run_id}").json()
        assert registered_detail["run"]["env_id"] == PIXEL_CATCH_ENV_ID
        assert registered_detail["run"]["spec"]["protocol"] == "greedy-checkpoint-10-seed-v1"
        assert registered_detail["run"]["spec"]["environment"]["action"] == {
            "type": "Discrete",
            "n": PIXEL_CATCH_ACTION_COUNT,
        }
        assert len(registered_detail["evaluations"]) == 1
        registered_evaluation = registered_detail["evaluations"][0]
        assert registered_evaluation["env_id"] == PIXEL_CATCH_ENV_ID
        assert registered_evaluation["checkpoint_id"] == checkpoint["checkpoint_id"]
        assert registered_evaluation["episode_seeds"] == list(range(1000, 1010))
        artifact = registry.get_artifact(registered_evaluation["artifact_ids"][0])
        assert artifact is not None
        artifact_payload = json.loads((tmp_path / artifact["path"]).read_text(encoding="utf-8"))
        assert artifact_payload["protocol"] == "greedy-checkpoint-10-seed-v1"
        assert artifact_payload["env_id"] == PIXEL_CATCH_ENV_ID

        mismatched_spec = dict(registered_detail["run"]["spec"])
        mismatched_spec["environment"] = {
            **mismatched_spec["environment"],
            "action": {"type": "Discrete", "n": 6},
        }
        registry.connection.execute(
            "UPDATE runs SET spec_json = ? WHERE run_id = ?",
            (json.dumps(mismatched_spec), evaluation_run_id),
        )
        with pytest.raises(RegistryError, match="environment specification"):
            registry.assert_run_complete(evaluation_run_id)

        profiles = client.get("/api/health")
        assert profiles.status_code == 200
        assert profiles.json()["jobs"] == "ready"
    client.close()
    jobs.close()
    registry.close()
