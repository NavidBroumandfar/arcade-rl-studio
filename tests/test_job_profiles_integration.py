"""Real subprocess acceptance checks for each advertised bounded job profile."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import pytest

from arcade_rl.jobs import JobManager
from arcade_rl.registry import Registry, sha256_file

ROOT = Path(__file__).parents[1]


def _wait_for_terminal(
    manager: JobManager,
    run_id: str,
    *,
    timeout: float = 90.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.poll(run_id)
        if job["status"] in {"complete", "failed", "interrupted"}:
            return job
        time.sleep(0.1)
    pytest.fail(f"job {run_id!r} did not reach a terminal state in {timeout:.0f}s")


def _assert_immutable_artifacts(registry: Registry, root: Path, run_id: str) -> None:
    artifacts = registry.list_artifacts(run_id)
    assert artifacts
    for artifact in artifacts:
        assert artifact["status"] == "completed"
        assert artifact["immutable"] is True
        assert artifact["available"] is True
        artifact_path = root / artifact["path"]
        assert artifact_path.is_file()
        assert artifact["sha256"] == sha256_file(artifact_path)
        assert artifact["bytes"] == artifact_path.stat().st_size


@pytest.mark.integration
def test_advertised_profiles_complete_with_profile_specific_registry_evidence(
    tmp_path: Path,
) -> None:
    """Run preflight, random evaluation, and bounded training as real child processes."""

    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    shutil.copy2(ROOT / "configs/pong_smoke.toml", config_dir / "pong_smoke.toml")
    registry = Registry(tmp_path / "data" / "arcade_rl.sqlite3", project_root=tmp_path)
    manager = JobManager(tmp_path, registry=registry)

    try:
        jobs: dict[str, dict[str, Any]] = {}
        for profile in ("preflight", "random_evaluate", "smoke_train"):
            run_id = f"verify-{profile.replace('_', '-')}"
            started = manager.start(profile, run_id=run_id)
            assert started["status"] == "running"
            job = _wait_for_terminal(manager, run_id)
            assert job["status"] == "complete", {
                "job": job,
                "stdout": (tmp_path / str(job["stdout_path"])).read_text(),
                "stderr": (tmp_path / str(job["stderr_path"])).read_text(),
            }
            assert job["return_code"] == 0
            jobs[profile] = job

            run = registry.assert_run_complete(run_id)
            assert run["status"] == "completed"
            assert run["spec"]["profile"] == profile
            assert run["claim"] == {"status": "not_a_learning_claim"}
            assert run["config_digest"]
            assert run["source_digest"]
            assert run["runtime_digest"]
            assert [
                (item["from_status"], item["to_status"])
                for item in registry.transitions(entity_type="run", entity_id=run_id)
            ] == [(None, "planned"), ("planned", "running"), ("running", "completed")]
            _assert_immutable_artifacts(registry, tmp_path, run_id)

        preflight_run = "verify-preflight"
        preflight_artifacts = registry.list_artifacts(preflight_run)
        assert [(item["kind"], item["role"]) for item in preflight_artifacts] == [
            ("json", "preflight")
        ]
        assert registry.list_checkpoints(preflight_run) == []
        assert registry.list_evaluations(preflight_run) == []

        random_run = "verify-random-evaluate"
        random_evaluations = registry.list_evaluations(random_run)
        assert len(random_evaluations) == 1
        random_evaluation = random_evaluations[0]
        assert random_evaluation["policy"] == "random"
        assert random_evaluation["checkpoint_id"] is None
        assert random_evaluation["epsilon"] == 0.0
        assert random_evaluation["episode_seeds"] == [1000]
        assert random_evaluation["episodes_requested"] == 1
        assert random_evaluation["episodes_completed"] == 1
        assert random_evaluation["aggregate"]["episodes"] == 1
        assert random_evaluation["aggregate"]["terminated_count"] == 1
        assert random_evaluation["aggregate"]["truncated_count"] == 0
        assert registry.list_checkpoints(random_run) == []

        training_run = "verify-smoke-train"
        checkpoints = registry.list_checkpoints(training_run)
        models = registry.list_models(training_run)
        metrics = registry.list_metrics(training_run)
        assert len(checkpoints) == len(models) == 1
        checkpoint = checkpoints[0]
        assert checkpoint["status"] == "completed"
        assert checkpoint["step"] == 128
        assert checkpoint["training_complete"] is False
        assert checkpoint["metadata"]["replay_state_serialized"] is False
        assert checkpoint["metadata"]["emulator_state_serialized"] is False
        checkpoint_path = tmp_path / checkpoint["path"]
        assert checkpoint["sha256"] == sha256_file(checkpoint_path)
        assert models[0]["checkpoint_id"] == checkpoint["checkpoint_id"]
        assert registry.list_evaluations(training_run) == []
        assert metrics[-1]["type"] == "bounded_stop"
        assert metrics[-1]["step"] == 128
        assert sum(event["type"] in {"bounded_stop", "complete"} for event in metrics) == 1
    finally:
        registry.close()
