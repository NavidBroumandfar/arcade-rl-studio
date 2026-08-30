"""Real local product-flow acceptance test."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from arcade_rl.api.app import AppSettings, create_app
from arcade_rl.jobs import JobManager
from arcade_rl.registry import Registry, RegistryError, sha256_file

ROOT = Path(__file__).parents[1]


@pytest.mark.integration
def test_smoke_job_reaches_registry_evaluation_api_and_real_playback(tmp_path: Path) -> None:
    """Exercise the same subprocess and HTTP seams used by the dashboard."""

    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    shutil.copy2(ROOT / "configs/pong_smoke.toml", config_dir / "pong_smoke.toml")
    registry = Registry(
        tmp_path / "data" / "arcade_rl.sqlite3",
        project_root=tmp_path,
    )
    jobs = JobManager(tmp_path, registry=registry)
    app = create_app(
        registry=registry,
        job_manager=jobs,
        settings=AppSettings(artifact_root=tmp_path),
    )

    def wait_for_job(client: TestClient, run_id: str, timeout: float = 60) -> dict[str, object]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            response = client.get(f"/api/jobs/{run_id}")
            assert response.status_code == 200
            job = response.json()["job"]
            if job["status"] in {"complete", "failed", "interrupted"}:
                return job
            time.sleep(0.1)
        pytest.fail(f"bounded job {run_id} did not reach a terminal state")

    with TestClient(app) as client:
        started = client.post("/api/jobs", json={"profile": "smoke_pipeline"})
        assert started.status_code == 202
        run_id = started.json()["job"]["run_id"]

        job = wait_for_job(client, run_id)
        assert job["status"] == "complete", job
        detail = client.get(f"/api/runs/{run_id}")
        assert detail.status_code == 200
        payload = detail.json()
        assert payload["run"]["status"] == "completed"
        assert len(payload["checkpoints"]) == 1
        assert len(payload["evaluations"]) == 1

        checkpoint = payload["checkpoints"][0]
        checkpoint_path = tmp_path / checkpoint["path"]
        assert checkpoint["training_complete"] is True
        assert checkpoint["sha256"] == sha256_file(checkpoint_path)
        assert checkpoint_path.parent == tmp_path / "data" / "models" / f"{run_id}-model"

        evaluation = payload["evaluations"][0]
        assert evaluation["policy"] == "checkpoint"
        assert evaluation["epsilon"] == 0.0
        assert evaluation["episode_seeds"] == [1000]
        assert evaluation["aggregate"]["episodes"] == 1
        assert evaluation["aggregate"]["terminated_count"] == 1
        assert evaluation["aggregate"]["truncated_count"] == 0

        model_id = f"{run_id}-model"
        manifest = client.get(f"/api/playback/{model_id}/manifest")
        assert manifest.status_code == 200
        assert manifest.json()["frame_count"] == 24
        first_frame = client.get(f"/api/playback/{model_id}/frame/0")
        assert first_frame.status_code == 200
        assert first_frame.headers["content-type"] == "image/png"
        assert first_frame.content.startswith(b"\x89PNG")

        evaluation_ids: list[str] = []
        evaluation_run_ids: list[str] = []
        for _ in range(2):
            started_evaluation = client.post(
                "/api/jobs",
                json={
                    "profile": "checkpoint_evaluate",
                    "checkpoint_id": checkpoint["checkpoint_id"],
                },
            )
            assert started_evaluation.status_code == 202
            evaluation_run_id = started_evaluation.json()["job"]["run_id"]
            evaluation_job = wait_for_job(client, evaluation_run_id)
            assert evaluation_job["status"] == "complete", evaluation_job
            evaluation_run_ids.append(evaluation_run_id)

            evaluation_detail = client.get(f"/api/runs/{evaluation_run_id}")
            assert evaluation_detail.status_code == 200
            evaluation_payload = evaluation_detail.json()
            assert evaluation_payload["run"]["status"] == "completed"
            assert evaluation_payload["run"]["spec"]["environment"]["action"] == {
                "type": "Discrete",
                "n": 6,
            }
            assert evaluation_payload["checkpoints"] == []
            assert len(evaluation_payload["evaluations"]) == 1
            registered = evaluation_payload["evaluations"][0]
            assert registered["checkpoint_id"] == checkpoint["checkpoint_id"]
            assert registered["episode_seeds"] == list(range(1000, 1010))
            assert registered["episodes_requested"] == 10
            assert registered["episodes_completed"] == 10
            assert registered["epsilon"] == 0.0
            assert registered["device"] == "cpu"
            assert len(registered["episodes"]) == 10
            evaluation_ids.append(registered["evaluation_id"])

        comparison = client.get(
            "/api/comparisons/checkpoints",
            params={
                "left_evaluation_id": evaluation_ids[0],
                "right_evaluation_id": evaluation_ids[1],
            },
        )
        assert comparison.status_code == 200
        comparison_payload = comparison.json()
        assert comparison_payload["matched"] is True
        assert comparison_payload["status"] == "matched"
        assert comparison_payload["protocol"]["mismatches"] == []
        assert comparison_payload["delta"]["mean_reward"] == 0.0
        assert len(comparison_payload["per_seed"]) == 10

        evaluation_record = registry.get_evaluation(evaluation_ids[0])
        assert evaluation_record is not None
        artifact = registry.get_artifact(evaluation_record["artifact_ids"][0])
        assert artifact is not None
        artifact_path = tmp_path / artifact["path"]
        artifact_path.write_text('{"tampered":true}\n', encoding="utf-8")
        with pytest.raises(RegistryError, match="SHA-256"):
            registry.assert_run_complete(evaluation_run_ids[0])

    transitions = registry.transitions(entity_type="run", entity_id=run_id)
    assert [(item["from_status"], item["to_status"]) for item in transitions] == [
        (None, "planned"),
        ("planned", "running"),
        ("running", "completed"),
    ]
    registry.close()
