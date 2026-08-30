"""Focused transport tests for the local control plane."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx2")
# Imports are intentionally after importorskip so the focused suite remains
# skippable in a dependency-free source checkout.
from fastapi.testclient import TestClient  # noqa: E402

from arcade_rl.api.app import AppSettings, create_app  # noqa: E402
from arcade_rl.jobs import ActiveRunError, JobManager  # noqa: E402
from arcade_rl.playback import FrameAsset  # noqa: E402
from arcade_rl.registry import Registry  # noqa: E402
from arcade_rl.version import __version__  # noqa: E402
from arcade_rl.web.app import create_web_app  # noqa: E402


class FakeRegistry:
    def __init__(self) -> None:
        self.runs = [
            {
                "run_id": "run-smoke-01",
                "status": "completed",
                "algorithm": "dqn",
                "env_id": "ALE/Pong-v5",
                "seed": 42,
                "device": "cpu",
                "config_digest": "c" * 64,
                "source_digest": "s" * 64,
                "runtime_digest": "r" * 64,
                "claim": "bounded local smoke verification",
                "limitations": ["single-seed descriptive evidence"],
                "command": "arcade-rl-train --config configs/pong_smoke.toml",
            }
        ]
        self.metrics = [
            {"metric_id": "metric-1", "run_id": "run-smoke-01", "step": 1, "loss": 0.9},
            {"metric_id": "metric-2", "run_id": "run-smoke-01", "step": 2, "loss": 0.5},
        ]
        self.checkpoints = [
            {
                "checkpoint_id": "checkpoint-smoke-01",
                "run_id": "run-smoke-01",
                "status": "completed",
                "training_complete": True,
                "sha256": "d" * 64,
            }
        ]
        self.evaluations = [
            {
                "evaluation_id": "evaluation-smoke-01",
                "run_id": "run-smoke-01",
                "policy": "checkpoint",
                "epsilon": 0.0,
                "aggregate": {
                    "mean_reward": -5.2,
                    "population_std_reward": 7.5,
                    "episodes": 2,
                },
            }
        ]
        self.artifacts: list[dict[str, Any]] = []

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return next((run for run in self.runs if run["run_id"] == run_id), None)

    def get_checkpoint(self, checkpoint_id: str) -> dict[str, Any] | None:
        return next(
            (
                checkpoint
                for checkpoint in self.checkpoints
                if checkpoint["checkpoint_id"] == checkpoint_id
            ),
            None,
        )

    def get_evaluation(self, evaluation_id: str) -> dict[str, Any] | None:
        return next(
            (
                evaluation
                for evaluation in self.evaluations
                if evaluation["evaluation_id"] == evaluation_id
            ),
            None,
        )

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        return next(
            (artifact for artifact in self.artifacts if artifact["artifact_id"] == artifact_id),
            None,
        )

    def list_runs(self) -> list[dict[str, Any]]:
        return self.runs

    def list_metrics(self, run_id: str | None = None) -> list[dict[str, Any]]:
        return [metric for metric in self.metrics if run_id is None or metric["run_id"] == run_id]

    def list_checkpoints(self, run_id: str | None = None) -> list[dict[str, Any]]:
        return [item for item in self.checkpoints if run_id is None or item["run_id"] == run_id]

    def list_models(self) -> list[dict[str, Any]]:
        return []

    def list_evaluations(
        self,
        run_id: str | None = None,
        checkpoint_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return [
            item
            for item in self.evaluations
            if (run_id is None or item["run_id"] == run_id)
            and (checkpoint_id is None or item.get("checkpoint_id") == checkpoint_id)
        ]


class FakeJobs:
    def __init__(self) -> None:
        self.job = {
            "job_id": "job-smoke-01",
            "run_id": "run-smoke-01",
            "status": "running",
            "profile": "smoke_pipeline",
        }
        self.payload: dict[str, Any] | None = None

    def create_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payload = payload
        return self.job

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.job if job_id == self.job["job_id"] else None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        if job_id != self.job["job_id"]:
            return None
        self.job["status"] = "interrupted"
        return self.job


class FakePlayback:
    def manifest(self, model_id: str) -> dict[str, Any]:
        return {
            "model_id": model_id,
            "gated": False,
            "frame_count": 1,
            "frames": [{"index": 0, "url": "/frame"}],
        }

    def frame(self, _model_id: str, _frame_index: int) -> FrameAsset:
        return FrameAsset(b"\x89PNG\r\n", "image/png", "e" * 64, 0)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(
        create_app(
            registry=FakeRegistry(),
            job_manager=FakeJobs(),
            playback_service=FakePlayback(),
            settings=AppSettings(static_dir=Path("src/arcade_rl/web/static")),
        )
    )


def test_health_and_registry_routes_expose_real_records(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["local_only"] is True
    assert health.json()["version"] == __version__
    assert client.get("/openapi.json").json()["info"]["version"] == __version__

    runs = client.get("/api/runs")
    assert runs.status_code == 200
    assert runs.json()["runs"][0]["run_id"] == "run-smoke-01"

    detail = client.get("/api/runs/run-smoke-01")
    assert detail.status_code == 200
    assert [point["step"] for point in detail.json()["metrics"]] == [1, 2]
    assert detail.json()["evaluations"][0]["aggregate"]["mean_reward"] == -5.2

    assert client.get("/api/checkpoints").json()["total"] == 1
    assert client.get("/api/models").json()["total"] == 1
    assert client.get("/api/evaluations").json()["total"] == 1


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/runs/Run-smoke-01"),
        ("get", "/api/runs/Run-smoke-01/metrics"),
        ("get", "/api/checkpoints/Checkpoint-smoke-01"),
        ("get", "/api/models/Model-smoke-01"),
        ("get", "/api/evaluations/Evaluation-smoke-01"),
        ("get", "/api/jobs/JOB-smoke-01"),
        ("post", "/api/jobs/JOB-smoke-01/cancel"),
        ("get", "/api/playback/Checkpoint-smoke-01/manifest"),
        ("get", "/api/playback/Checkpoint-smoke-01/frame/0"),
    ],
)
def test_api_maps_malformed_identifiers_to_422(
    client: TestClient,
    method: str,
    path: str,
) -> None:
    response = getattr(client, method)(path)
    assert response.status_code == 422
    assert "invalid" in response.json()["detail"]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/runs/run-missing-01"),
        ("get", "/api/runs/run-missing-01/metrics"),
        ("get", "/api/checkpoints/checkpoint-missing-01"),
        ("get", "/api/models/model-missing-01"),
        ("get", "/api/evaluations/evaluation-missing-01"),
        ("get", "/api/jobs/job-missing-01"),
        ("post", "/api/jobs/job-missing-01/cancel"),
    ],
)
def test_api_keeps_unknown_valid_identifiers_at_404(
    client: TestClient,
    method: str,
    path: str,
) -> None:
    response = getattr(client, method)(path)
    assert response.status_code == 404


def test_real_job_manager_keeps_unknown_valid_run_and_job_ids_at_404(
    tmp_path: Path,
) -> None:
    registry = Registry(tmp_path / "data" / "arcade_rl.sqlite3", project_root=tmp_path)
    manager = JobManager(tmp_path, registry=registry)
    app = create_app(registry=registry, job_manager=manager)

    try:
        with TestClient(app) as real_client:
            assert real_client.get("/api/runs/valid-but-missing").status_code == 404
            assert real_client.get("/api/jobs/valid-but-missing").status_code == 404
            assert real_client.post("/api/jobs/valid-but-missing/cancel").status_code == 404
    finally:
        registry.close()


def test_named_job_create_poll_cancel_workflow(client: TestClient) -> None:
    created = client.post("/api/jobs", json={"profile": "smoke_pipeline"})
    assert created.status_code == 202
    assert created.json()["job"]["job_id"] == "job-smoke-01"

    status = client.get("/api/jobs/job-smoke-01")
    assert status.status_code == 200
    assert status.json()["job"]["status"] == "running"

    cancelled = client.post("/api/jobs/job-smoke-01/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["job"]["status"] == "interrupted"


def test_api_rejects_arbitrary_commands_and_unknown_profiles(
    client: TestClient,
) -> None:
    command = client.post("/api/jobs", json={"profile": "smoke_pipeline", "command": "rm -rf /"})
    assert command.status_code == 422
    profile = client.post("/api/jobs", json={"profile": "custom_shell"})
    assert profile.status_code == 422
    override = client.post(
        "/api/jobs",
        json={"profile": "smoke_pipeline", "device": "cuda", "max_steps": 999},
    )
    assert override.status_code == 422
    assert "profile" in override.json()["detail"]


def test_api_accepts_only_registered_checkpoint_input_for_evaluation() -> None:
    jobs = FakeJobs()
    app = create_app(registry=FakeRegistry(), job_manager=jobs, playback_service=FakePlayback())
    with TestClient(app) as api_client:
        missing = api_client.post("/api/jobs", json={"profile": "checkpoint_evaluate"})
        assert missing.status_code == 422
        invalid = api_client.post(
            "/api/jobs",
            json={"profile": "checkpoint_evaluate", "checkpoint_id": "../escape"},
        )
        assert invalid.status_code == 422
        valid = api_client.post(
            "/api/jobs",
            json={
                "profile": "checkpoint_evaluate",
                "checkpoint_id": "checkpoint-smoke-01",
            },
        )
        assert valid.status_code == 202
        assert jobs.payload == {
            "profile": "checkpoint_evaluate",
            "checkpoint_id": "checkpoint-smoke-01",
        }


def test_api_checkpoint_comparison_requires_explicit_ids_and_returns_delta() -> None:
    registry = FakeRegistry()
    common = {
        "run_id": "run-smoke-01",
        "status": "completed",
        "policy": "checkpoint",
        "env_id": "ALE/Pong-v5",
        "config_digest": "c" * 64,
        "source_digest": "a" * 64,
        "episode_seeds": [1000, 1001],
        "episodes_requested": 2,
        "episodes_completed": 2,
        "epsilon": 0.0,
        "device": "cpu",
        "reward_semantics": {"evaluation_reward_clipped": False},
        "runtime": {"python": "3.13"},
    }
    registry.evaluations = [
        {
            **common,
            "evaluation_id": "evaluation-smoke-01",
            "checkpoint_id": "checkpoint-smoke-01",
            "artifact_ids": ["artifact-smoke-01"],
            "episodes": [
                {
                    "episode": 1,
                    "seed": 1000,
                    "reward": 1.0,
                    "length": 2,
                    "terminated": True,
                    "truncated": False,
                },
                {
                    "episode": 2,
                    "seed": 1001,
                    "reward": -1.0,
                    "length": 2,
                    "terminated": True,
                    "truncated": False,
                },
            ],
            "aggregate": {"mean_reward": 0.0, "population_std_reward": 1.0},
        },
        {
            **common,
            "evaluation_id": "evaluation-smoke-02",
            "checkpoint_id": "checkpoint-smoke-02",
            "artifact_ids": ["artifact-smoke-02"],
            "episodes": [
                {
                    "episode": 1,
                    "seed": 1000,
                    "reward": 3.0,
                    "length": 2,
                    "terminated": True,
                    "truncated": False,
                },
                {
                    "episode": 2,
                    "seed": 1001,
                    "reward": 1.0,
                    "length": 2,
                    "terminated": True,
                    "truncated": False,
                },
            ],
            "aggregate": {"mean_reward": 2.0, "population_std_reward": 1.0},
        },
    ]
    registry.checkpoints = [
        {
            "checkpoint_id": "checkpoint-smoke-01",
            "run_id": "run-smoke-01",
            "status": "completed",
            "training_complete": True,
            "sha256": "d" * 64,
        },
        {
            "checkpoint_id": "checkpoint-smoke-02",
            "run_id": "run-smoke-01",
            "status": "completed",
            "training_complete": True,
            "sha256": "e" * 64,
        },
    ]
    registry.artifacts = [
        {
            "artifact_id": "artifact-smoke-01",
            "run_id": "run-smoke-01",
            "checkpoint_id": "checkpoint-smoke-01",
            "evaluation_id": "evaluation-smoke-01",
            "status": "completed",
            "kind": "json",
            "role": "evaluation",
            "immutable": True,
            "sha256": "1" * 64,
        },
        {
            "artifact_id": "artifact-smoke-02",
            "run_id": "run-smoke-01",
            "checkpoint_id": "checkpoint-smoke-02",
            "evaluation_id": "evaluation-smoke-02",
            "status": "completed",
            "kind": "json",
            "role": "evaluation",
            "immutable": True,
            "sha256": "2" * 64,
        },
    ]
    app = create_app(registry=registry, job_manager=FakeJobs(), playback_service=FakePlayback())
    with TestClient(app) as api_client:
        assert api_client.get("/api/comparisons/checkpoints").status_code == 422
        response = api_client.get(
            "/api/comparisons/checkpoints",
            params={
                "left_evaluation_id": "evaluation-smoke-01",
                "right_evaluation_id": "evaluation-smoke-02",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["matched"] is True
        assert payload["status"] == "matched"
        assert payload["delta"]["mean_reward"] == 2.0
        assert payload["delta"]["per_seed_reward"][1]["delta_reward"] == 2.0
        assert payload["per_seed"][1]["delta"] == 2.0


def test_api_rejects_untrusted_host_and_reports_job_conflict() -> None:
    class BusyJobs(FakeJobs):
        def create_job(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise ActiveRunError("one local job is already active")

    app = create_app(
        registry=FakeRegistry(),
        job_manager=BusyJobs(),
        playback_service=FakePlayback(),
    )
    with TestClient(app) as protected:
        assert protected.get("/api/health", headers={"Host": "evil.example"}).status_code == 400
        conflict = protected.post("/api/jobs", json={"profile": "smoke_pipeline"})
        assert conflict.status_code == 409
        assert "already active" in conflict.json()["detail"]


def test_health_reports_non_loopback_bind_truthfully() -> None:
    app = create_app(
        registry=FakeRegistry(),
        job_manager=FakeJobs(),
        playback_service=FakePlayback(),
        settings=AppSettings(host="0.0.0.0"),
    )
    with TestClient(app) as exposed:
        health = exposed.get("/api/health").json()
        assert health["bind"] == "0.0.0.0"
        assert health["local_only"] is False


def test_playback_routes_return_registered_bytes_and_manifest(
    client: TestClient,
) -> None:
    manifest = client.get("/api/playback/checkpoint-smoke-01/manifest")
    assert manifest.status_code == 200
    assert manifest.json()["gated"] is False

    frame = client.get("/api/playback/checkpoint-smoke-01/frame/0")
    assert frame.status_code == 200
    assert frame.headers["content-type"] == "image/png"
    assert frame.content.startswith(b"\x89PNG")


def test_real_registry_bootstrap_gates_missing_playback_truthfully(
    tmp_path: Path,
) -> None:
    registry = Registry(tmp_path / "arcade_rl.sqlite3", project_root=tmp_path)
    registry.create_run(
        {
            "run_id": "run-real-01",
            "algorithm": "dqn",
            "env_id": "ALE/Pong-v5",
            "status": "planned",
            "seed": 42,
            "device": "cpu",
            "spec": {},
            "config_digest": "c" * 64,
            "source_digest": "b" * 64,
            "runtime_digest": "d" * 64,
            "runtime": {"python": "3.13"},
            "command": "arcade-rl worker",
            "claim": "bounded verification",
            "limitations": ["single seed"],
        }
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_bytes = b"registered checkpoint"
    checkpoint_path.write_bytes(checkpoint_bytes)
    registry.create_checkpoint(
        {
            "checkpoint_id": "checkpoint-real-01",
            "run_id": "run-real-01",
            "status": "completed",
            "step": 128,
            "training_complete": True,
            "path": "checkpoint.pt",
            "available": True,
            "sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
            "bytes": len(checkpoint_bytes),
            "format": "torch",
        }
    )
    registry.create_evaluation(
        {
            "evaluation_id": "evaluation-real-01",
            "run_id": "run-real-01",
            "checkpoint_id": "checkpoint-real-01",
            "status": "completed",
            "policy": "checkpoint",
            "env_id": "ALE/Pong-v5",
            "config_digest": "c" * 64,
            "source_digest": "b" * 64,
            "seed": 1000,
            "episode_seeds": [1000],
            "episodes": [
                {
                    "episode": 1,
                    "reward": 0.0,
                    "length": 1,
                    "terminated": True,
                    "truncated": False,
                }
            ],
            "episodes_requested": 1,
            "episodes_completed": 1,
            "epsilon": 0.0,
            "device": "cpu",
            "aggregate": {"mean_reward": 0.0, "population_std_reward": 0.0},
            "reward_semantics": {"source": "environment"},
        }
    )
    registry.create_artifact(
        {
            "artifact_id": "artifact-real-01",
            "run_id": "run-real-01",
            "checkpoint_id": "checkpoint-real-01",
            "status": "completed",
            "kind": "checkpoint",
            "role": "model",
            "path": "checkpoint.pt",
            "available": True,
            "sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
            "bytes": len(checkpoint_bytes),
            "mime_type": "application/octet-stream",
            "immutable": True,
        }
    )
    registry.transition_run("run-real-01", "running")
    registry.transition_run("run-real-01", "completed")
    registry.create_model(
        {
            "model_id": "model-real-01",
            "run_id": "run-real-01",
            "status": "completed",
            "name": "Pong smoke checkpoint",
            "available": False,
        }
    )
    app = create_app(
        registry=registry,
        job_manager=FakeJobs(),
        settings=AppSettings(artifact_root=tmp_path),
    )
    with TestClient(app) as real_client:
        assert real_client.get("/api/health").json()["registry"] == "ready"
        assert real_client.get("/api/playback/not-registered/manifest").status_code == 404
        assert real_client.get("/api/playback/model-real-01/manifest").status_code == 409
    registry.close()


def test_web_app_serves_same_process_dashboard_and_static_assets() -> None:
    app = create_web_app(
        registry=FakeRegistry(),
        job_manager=FakeJobs(),
        playback_service=FakePlayback(),
    )
    with TestClient(app) as web_client:
        page = web_client.get("/")
        assert page.status_code == 200
        assert "ArcadeRL Studio" in page.text
        assert "Registered playback" in page.text
        assert web_client.get("/static/styles.css").status_code == 200
        assert web_client.get("/api/health").json()["local_only"] is True
