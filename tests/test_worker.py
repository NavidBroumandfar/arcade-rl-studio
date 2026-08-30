from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import arcade_rl.worker as worker
from arcade_rl.config import load_config
from arcade_rl.jobs import ProfileSpec, read_json
from arcade_rl.registry import json_digest


@dataclass(frozen=True)
class _TrainingResult:
    checkpoint_path: Path
    metrics_path: Path
    status: str = "bounded_stop"

    def to_dict(self) -> dict[str, object]:
        return {
            "checkpoint_path": self.checkpoint_path,
            "metrics_path": self.metrics_path,
            "status": self.status,
            "steps": 3,
        }


@dataclass(frozen=True)
class _EvaluationResult:
    checkpoint: Path

    def to_dict(self) -> dict[str, object]:
        return {
            "checkpoint": self.checkpoint,
            "evaluation_complete": True,
            "aggregate": {"episodes": 1, "mean_reward": -21.0},
        }


def test_smoke_pipeline_calls_real_train_then_greedy_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "test.toml").write_text("[environment]\n")
    job_dir = tmp_path / "data" / "jobs" / "pipeline"
    job_dir.mkdir(parents=True)
    calls: list[tuple[str, object]] = []

    def fake_train(config: Path, run_dir: Path, **kwargs: object) -> _TrainingResult:
        calls.append(("train", kwargs))
        run_dir.mkdir(parents=True)
        checkpoint = run_dir / "checkpoint.pt"
        metrics = run_dir / "metrics.jsonl"
        checkpoint.write_bytes(b"checkpoint")
        metrics.write_text('{"type":"bounded_stop"}\n')
        return _TrainingResult(checkpoint, metrics)

    def fake_evaluate(config: Path, checkpoint: Path, **kwargs: object) -> _EvaluationResult:
        calls.append(("evaluate", kwargs))
        assert checkpoint.exists()
        return _EvaluationResult(checkpoint)

    def fake_playback(
        config: Path,
        checkpoint: Path,
        output: Path,
        **kwargs: object,
    ) -> dict[str, object]:
        calls.append(("playback", kwargs))
        assert checkpoint.exists()
        frames = output / "frames"
        frames.mkdir(parents=True)
        frame = frames / "frame-000000.png"
        frame.write_bytes(b"png")
        manifest = {
            "checkpoint_sha256": hashlib.sha256(b"checkpoint").hexdigest(),
            "frames": [
                {
                    "index": 0,
                    "path": "frames/frame-000000.png",
                    "sha256": hashlib.sha256(b"png").hexdigest(),
                    "bytes": 3,
                    "mime": "image/png",
                    "width": 160,
                    "height": 210,
                }
            ],
        }
        (output / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    monkeypatch.setattr(
        worker,
        "PROFILE_SPECS",
        {
            **worker.PROFILE_SPECS,
            "smoke_pipeline": ProfileSpec(
                "smoke_pipeline", config="configs/test.toml", max_steps=3, episodes=1
            ),
        },
    )
    monkeypatch.setattr(worker, "train", fake_train)
    monkeypatch.setattr(worker, "evaluate_checkpoint", fake_evaluate)
    monkeypatch.setattr(worker, "capture_checkpoint_playback", fake_playback)

    payload = worker.execute_profile(
        "smoke_pipeline",
        run_id="pipeline",
        project_root=tmp_path,
        run_dir=job_dir,
    )

    assert [name for name, _ in calls] == ["train", "evaluate", "playback"]
    assert calls[0][1] == {"device": "cpu", "max_steps": 3}
    assert calls[1][1] == {"episodes": 1, "seed": 1000, "device": "cpu"}
    assert calls[2][1] == {"seed": 1000, "max_frames": 24, "device": "cpu"}
    assert payload["training"]["checkpoint_path"] == "data/models/pipeline-model/checkpoint.pt"
    assert payload["evaluation"]["checkpoint"] == "data/models/pipeline-model/checkpoint.pt"
    assert payload["artifacts"]["checkpoint"]["sha256"] == hashlib.sha256(b"checkpoint").hexdigest()
    assert payload["playback"]["frames"][0]["path"].endswith(
        "data/runs/pipeline/playback/frames/frame-000000.png"
    )
    assert (tmp_path / "data/runs/pipeline/training.json").exists()
    assert (tmp_path / "data/runs/pipeline/evaluation.json").exists()


def test_profile_result_writes_atomic_json_and_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "test.toml").write_text("[environment]\n")
    job_dir = tmp_path / "data" / "jobs" / "random"
    job_dir.mkdir(parents=True)
    monkeypatch.setattr(
        worker,
        "PROFILE_SPECS",
        {
            **worker.PROFILE_SPECS,
            "random_evaluate": ProfileSpec(
                "random_evaluate", config="configs/test.toml", episodes=1
            ),
        },
    )
    monkeypatch.setattr(
        worker,
        "evaluate_random",
        lambda config, **kwargs: _EvaluationResult(Path("unused-checkpoint")),
    )

    payload = worker.execute_profile(
        "random_evaluate",
        run_id="random",
        project_root=tmp_path,
        run_dir=job_dir,
    )

    evaluation_file = tmp_path / "data/runs/random/evaluation.json"
    assert read_json(evaluation_file)["evaluation_complete"] is True
    assert payload["artifacts"]["evaluation"]["path"] == "data/runs/random/evaluation.json"
    assert (
        payload["artifacts"]["evaluation"]["sha256"]
        == hashlib.sha256(evaluation_file.read_bytes()).hexdigest()
    )


def test_worker_records_missing_ale_as_honest_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "job"
    run_dir.mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pong_smoke.toml").write_text("[environment]\n")
    state_path = run_dir / "state.json"
    result_path = run_dir / "result.json"
    state_path.write_text(json.dumps({"run_id": "missing-ale", "status": "pending"}))
    monkeypatch.setattr(
        worker,
        "run_preflight",
        lambda config: (_ for _ in ()).throw(
            ModuleNotFoundError("ale_py / Atari ROM support unavailable")
        ),
    )
    args = argparse.Namespace(
        profile="preflight",
        run_id="missing-ale",
        project_root=tmp_path,
        run_dir=run_dir,
        state_file=state_path,
        result_file=result_path,
    )

    return_code = worker._run(args)

    assert return_code == 1
    result = read_json(result_path)
    assert result["status"] == "failed"
    assert result["error"]["type"] == "ModuleNotFoundError"
    assert "ROM support unavailable" in result["error"]["message"]
    assert read_json(state_path)["status"] == "failed"


def test_checkpoint_evaluate_resolves_registered_bytes_without_copying_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "pong_smoke.toml"
    config_path.write_text(
        """
[environment]
env_id = "CartPole-v1"
frame_skip = 1
frame_stack = 1
screen_size = 4
noop_max = 0

[training]
total_steps = 4
learning_starts = 1
train_frequency = 1
batch_size = 1
replay_capacity = 1
target_update_frequency = 1
checkpoint_frequency = 1

[evaluation]
episodes = 10
epsilon = 0.0
seed = 1000
""".strip()
        + "\n",
        encoding="utf-8",
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_bytes = b"registered checkpoint bytes\n"
    checkpoint_path.write_bytes(checkpoint_bytes)
    config = load_config(config_path)
    digest = json_digest(config.to_dict())
    checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
    target_run = {
        "run_id": "training-run",
        "env_id": "CartPole-v1",
        "config_digest": digest,
        "source_digest": "b" * 64,
        "spec": {"config": "configs/pong_smoke.toml"},
    }
    checkpoint = {
        "checkpoint_id": "checkpoint-1",
        "run_id": "training-run",
        "status": "completed",
        "available": True,
        "path": "checkpoint.pt",
        "sha256": checkpoint_sha,
        "bytes": len(checkpoint_bytes),
        "config_digest": digest,
        "source_digest": "b" * 64,
    }
    model = {
        "model_id": "model-1",
        "run_id": "training-run",
        "checkpoint_id": "checkpoint-1",
        "status": "completed",
        "path": "checkpoint.pt",
        "sha256": checkpoint_sha,
    }

    class _Registry:
        def get_checkpoint(self, identifier: str) -> dict[str, Any] | None:
            return checkpoint if identifier == "checkpoint-1" else None

        def get_run(self, identifier: str) -> dict[str, Any] | None:
            return target_run if identifier == "training-run" else None

        def list_models(self, run_id: str) -> list[dict[str, Any]]:
            return [model] if run_id == "training-run" else []

        def close(self) -> None:
            pass

    class _Evaluation:
        def to_dict(self) -> dict[str, Any]:
            episodes = [
                {
                    "episode": index + 1,
                    "seed": seed,
                    "reward": float(index),
                    "length": 1,
                    "terminated": True,
                    "truncated": False,
                }
                for index, seed in enumerate(range(1000, 1010))
            ]
            return {
                "policy": "checkpoint",
                "env_id": "CartPole-v1",
                "checkpoint_sha256": checkpoint_sha,
                "episode_seeds": list(range(1000, 1010)),
                "episodes": episodes,
                "aggregate": {"episodes": 10, "mean_reward": 4.5, "std_reward": 2.8722813232690143},
                "runtime_versions": {"python": "test"},
            }

    calls: list[dict[str, Any]] = []

    def fake_evaluate(config_value: Path, checkpoint_value: Path, **kwargs: Any) -> _Evaluation:
        assert config_value == config_path
        assert checkpoint_value == checkpoint_path
        calls.append(kwargs)
        return _Evaluation()

    monkeypatch.setattr(worker, "_open_existing_registry", lambda root: _Registry())
    monkeypatch.setattr(worker, "evaluate_checkpoint", fake_evaluate)
    job_dir = tmp_path / "data" / "jobs" / "evaluation-job"
    job_dir.mkdir(parents=True)

    payload = worker.execute_profile(
        "checkpoint_evaluate",
        run_id="evaluation-job",
        checkpoint_id="checkpoint-1",
        project_root=tmp_path,
        run_dir=job_dir,
    )

    assert calls == [{"episode_seeds": tuple(range(1000, 1010)), "device": "cpu"}]
    assert payload["checkpoint_id"] == "checkpoint-1"
    assert payload["model_id"] == "model-1"
    assert payload["evaluation"]["protocol"] == "greedy-checkpoint-10-seed-v1"
    assert payload["evaluation"]["config_path"] == "configs/pong_smoke.toml"
    assert not (tmp_path / "data" / "models" / "evaluation-job-model").exists()
    assert checkpoint_path.read_bytes() == checkpoint_bytes
    output = tmp_path / "data" / "runs" / "evaluation-job" / "evaluation.json"
    assert output.is_file()
    assert (
        payload["artifacts"]["evaluation"]["sha256"]
        == hashlib.sha256(output.read_bytes()).hexdigest()
    )
