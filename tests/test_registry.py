from __future__ import annotations

import json
from pathlib import Path

import pytest

from arcade_rl.registry import (
    InvalidTransitionError,
    Registry,
    RegistryError,
    UnknownFieldError,
    json_digest,
    sha256_file,
)


def _digest(letter: str) -> str:
    return letter * 64


def _run(run_id: str = "fixture-run") -> dict[str, object]:
    spec = {"environment": {"id": "Fixture-v0"}, "training": {"steps": 3}}
    runtime = {"python": "3.13", "device": "cpu"}
    return {
        "run_id": run_id,
        "algorithm": "fixture-dqn",
        "env_id": "Fixture-v0",
        "seed": 7,
        "device": "cpu",
        "spec": spec,
        "config_digest": json_digest(spec),
        "source_digest": _digest("a"),
        "runtime_digest": json_digest(runtime),
        "runtime": runtime,
        "command": "fixture command",
        "claim": {"classification": "verification_only"},
        "limitations": ["fixture"],
    }


def _populate_smoke_pipeline(registry: Registry, root: Path) -> None:
    """Create the complete registry graph used by smoke completion gates."""

    record = _run("pipeline-gate-run")
    record["spec"] = {**record["spec"], "profile": "smoke_pipeline"}  # type: ignore[dict-item]
    record["config_digest"] = json_digest(record["spec"])
    config_digest = str(record["config_digest"])
    source_digest = str(record["source_digest"])
    checkpoint_path = root / "checkpoint.bin"
    checkpoint_path.write_bytes(b"checkpoint")
    metrics_path = root / "metrics.jsonl"
    metrics_path.write_text(
        '{"type":"complete","status":"complete","step":3,"path":"checkpoint.bin"}\n',
        encoding="utf-8",
    )
    evaluation_path = root / "evaluation.json"
    evaluation_path.write_text("{}\n", encoding="utf-8")
    frame_path = root / "playback" / "frames" / "frame-000000.png"
    frame_path.parent.mkdir(parents=True)
    frame_path.write_bytes(b"png")
    manifest_path = root / "playback" / "manifest.json"
    manifest = {
        "policy": "greedy_checkpoint",
        "epsilon": 0.0,
        "render_mode": "rgb_array",
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_step": 3,
        "checkpoint_status": "complete",
        "checkpoint_training_complete": True,
        "config": record["spec"],
        "config_sha256": config_digest,
        "frame_count": 1,
        "steps": 1,
        "frames": [
            {
                "index": 0,
                "path": "frames/frame-000000.png",
                "sha256": sha256_file(frame_path),
                "bytes": frame_path.stat().st_size,
                "mime": "image/png",
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    registry.create_run(record)
    registry.create_checkpoint(
        {
            "checkpoint_id": "pipeline-gate-checkpoint",
            "run_id": record["run_id"],
            "status": "completed",
            "step": 3,
            "training_complete": True,
            "path": checkpoint_path.name,
            "available": True,
            "sha256": sha256_file(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
            "config_digest": config_digest,
            "source_digest": source_digest,
            "format": "binary",
        }
    )
    registry.create_model(
        {
            "model_id": "pipeline-gate-model",
            "run_id": record["run_id"],
            "checkpoint_id": "pipeline-gate-checkpoint",
            "status": "completed",
            "name": "fixture smoke model",
            "path": checkpoint_path.name,
            "available": True,
            "sha256": sha256_file(checkpoint_path),
            "config_digest": config_digest,
            "source_digest": source_digest,
        }
    )
    registry.create_evaluation(
        {
            "evaluation_id": "pipeline-gate-evaluation",
            "run_id": record["run_id"],
            "checkpoint_id": "pipeline-gate-checkpoint",
            "status": "completed",
            "policy": "checkpoint",
            "env_id": "Fixture-v0",
            "config_digest": config_digest,
            "source_digest": source_digest,
            "seed": 1000,
            "episode_seeds": [1000],
            "episodes": [
                {
                    "episode": 1,
                    "seed": 1000,
                    "reward": 1.0,
                    "length": 2,
                    "terminated": True,
                    "truncated": False,
                }
            ],
            "epsilon": 0.0,
            "device": "cpu",
            "aggregate": {
                "episodes": 1,
                "mean_reward": 1.0,
                "std_reward_population": 0.0,
            },
            "reward_semantics": {"evaluation_reward_clipped": False},
            "runtime": {"python": "3.13"},
            "artifact_ids": ["pipeline-gate-evaluation-artifact"],
        }
    )
    registry.create_artifact(
        {
            "artifact_id": "pipeline-gate-metrics-artifact",
            "run_id": record["run_id"],
            "status": "completed",
            "kind": "jsonl",
            "role": "training_metrics",
            "path": metrics_path.name,
            "sha256": sha256_file(metrics_path),
            "bytes": metrics_path.stat().st_size,
            "mime_type": "application/x-ndjson",
        }
    )
    registry.create_artifact(
        {
            "artifact_id": "pipeline-gate-evaluation-artifact",
            "run_id": record["run_id"],
            "evaluation_id": "pipeline-gate-evaluation",
            "status": "completed",
            "kind": "json",
            "role": "evaluation",
            "path": evaluation_path.name,
            "sha256": sha256_file(evaluation_path),
            "bytes": evaluation_path.stat().st_size,
            "mime_type": "application/json",
        }
    )
    registry.create_artifact(
        {
            "artifact_id": "pipeline-gate-manifest-artifact",
            "run_id": record["run_id"],
            "checkpoint_id": "pipeline-gate-checkpoint",
            "model_id": "pipeline-gate-model",
            "status": "completed",
            "kind": "json",
            "role": "playback_manifest",
            "path": "playback/manifest.json",
            "sha256": sha256_file(manifest_path),
            "bytes": manifest_path.stat().st_size,
            "mime_type": "application/json",
        }
    )
    registry.create_artifact(
        {
            "artifact_id": "pipeline-gate-frame-000000",
            "run_id": record["run_id"],
            "checkpoint_id": "pipeline-gate-checkpoint",
            "evaluation_id": "pipeline-gate-evaluation",
            "model_id": "pipeline-gate-model",
            "status": "completed",
            "kind": "frame",
            "role": "rgb_array_playback_frame",
            "path": "playback/frames/frame-000000.png",
            "sha256": sha256_file(frame_path),
            "bytes": frame_path.stat().st_size,
            "mime_type": "image/png",
            "metadata": {"index": 0},
        }
    )
    registry.transition_run(record["run_id"], "running")


def test_init_migration_is_wal_and_idempotent(tmp_path: Path) -> None:
    database = tmp_path / "data" / "arcade_rl.sqlite3"
    with Registry(database, project_root=tmp_path) as registry:
        assert registry.connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert registry.connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        tables = {
            row[0]
            for row in registry.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"runs", "checkpoints", "evaluations", "artifacts", "models"} <= tables
    with Registry(database, project_root=tmp_path) as registry:
        assert registry.list_runs() == []


def test_run_transitions_are_explicit_and_terminal(tmp_path: Path) -> None:
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        registry.create_run(_run())
        registry.transition_run("fixture-run", "running", expected_status="planned")
        registry.transition_run("fixture-run", "failed", reason="fixture failure")
        with pytest.raises(InvalidTransitionError):
            registry.transition_run("fixture-run", "running")
        transitions = registry.transitions(entity_type="run", entity_id="fixture-run")
        assert [item["to_status"] for item in transitions] == ["planned", "running", "failed"]


def test_warm_restart_cannot_claim_continuous(tmp_path: Path) -> None:
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        record = _run("warm-restart-run")
        record.update({"warm_restart": True, "continuous_claim_allowed": True})
        with pytest.raises(RegistryError, match="continuous"):
            registry.create_run(record)


def test_warm_restart_requires_parent_hash_and_boundary(tmp_path: Path) -> None:
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        registry.create_run(_run("parent-run"))
        parent_checkpoint = tmp_path / "parent-checkpoint.bin"
        parent_checkpoint.write_bytes(b"parent checkpoint")
        parent_sha = sha256_file(parent_checkpoint)
        registry.create_checkpoint(
            {
                "checkpoint_id": "parent-checkpoint",
                "run_id": "parent-run",
                "status": "completed",
                "step": 3,
                "training_complete": True,
                "path": parent_checkpoint.name,
                "available": True,
                "sha256": parent_sha,
                "config_digest": _run("parent-run")["config_digest"],
                "source_digest": _digest("a"),
                "format": "binary",
            }
        )
        missing = _run("warm-restart-run")
        missing.update({"warm_restart": True, "continuous_claim_allowed": False})
        with pytest.raises(RegistryError, match="parent run"):
            registry.create_run(missing)

        mismatched = _run("mismatched-restart-run")
        mismatched["parent_run_id"] = "parent-run"
        mismatched["warm_restart"] = True
        mismatched["continuous_claim_allowed"] = False
        mismatched["spec"] = {
            **mismatched["spec"],  # type: ignore[dict-item]
            "resume": {
                "parent_checkpoint_sha256": _digest("c"),
                "boundary_step": 3,
                "boundary_recorded": True,
                "replay_state_serialized": False,
                "emulator_state_serialized": False,
            },
        }
        with pytest.raises(RegistryError, match="registered parent checkpoint"):
            registry.create_run(mismatched)

        valid = _run("warm-restart-run")
        valid["parent_run_id"] = "parent-run"
        valid["warm_restart"] = True
        valid["continuous_claim_allowed"] = False
        valid["spec"] = {
            **valid["spec"],  # type: ignore[dict-item]
            "resume": {
                "parent_checkpoint_sha256": parent_sha,
                "boundary_step": 3,
                "boundary_recorded": True,
                "replay_state_serialized": False,
                "emulator_state_serialized": False,
            },
        }
        created = registry.create_run(valid)
        assert created["warm_restart"] is True
        assert created["continuous_claim_allowed"] is False


def test_registered_metrics_query_rehashes_and_validates(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text('{"type":"complete","status":"complete","step":3}\n', encoding="utf-8")
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        registry.create_run(_run("metrics-run"))
        registry.create_artifact(
            {
                "artifact_id": "metrics-artifact",
                "run_id": "metrics-run",
                "status": "completed",
                "kind": "jsonl",
                "role": "training_metrics",
                "path": metrics_path.name,
                "sha256": sha256_file(metrics_path),
                "mime_type": "application/x-ndjson",
            }
        )

        assert registry.list_metrics("metrics-run") == [
            {
                "run_id": "metrics-run",
                "type": "complete",
                "status": "complete",
                "step": 3,
            }
        ]
        metrics_path.write_text(
            '{"type":"complete","status":"complete","step":4}\n', encoding="utf-8"
        )
        with pytest.raises(RegistryError, match="SHA-256"):
            registry.list_metrics("metrics-run")


def test_smoke_pipeline_completion_requires_registered_metrics(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "checkpoint.bin"
    checkpoint_path.write_bytes(b"checkpoint")
    frame_path = tmp_path / "frame.png"
    frame_path.write_bytes(b"png")
    record = _run("pipeline-run")
    record["spec"] = {**record["spec"], "profile": "smoke_pipeline"}  # type: ignore[dict-item]
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        registry.create_run(record)
        registry.create_checkpoint(
            {
                "checkpoint_id": "pipeline-checkpoint",
                "run_id": "pipeline-run",
                "status": "completed",
                "step": 3,
                "training_complete": True,
                "path": checkpoint_path.name,
                "available": True,
                "sha256": sha256_file(checkpoint_path),
                "config_digest": record["config_digest"],
                "source_digest": record["source_digest"],
                "format": "binary",
            }
        )
        registry.create_evaluation(
            {
                "evaluation_id": "pipeline-evaluation",
                "run_id": "pipeline-run",
                "checkpoint_id": "pipeline-checkpoint",
                "status": "completed",
                "policy": "checkpoint",
                "env_id": "Fixture-v0",
                "config_digest": record["config_digest"],
                "source_digest": record["source_digest"],
                "seed": 1000,
                "episode_seeds": [1000],
                "episodes": [
                    {
                        "episode": 1,
                        "seed": 1000,
                        "reward": 1.0,
                        "length": 2,
                        "terminated": True,
                        "truncated": False,
                    }
                ],
                "epsilon": 0.0,
                "device": "cpu",
                "aggregate": {
                    "episodes": 1,
                    "mean_reward": 1.0,
                    "std_reward_population": 0.0,
                },
                "reward_semantics": {"evaluation_reward_clipped": False},
                "runtime": {"python": "3.13"},
            }
        )
        registry.create_artifact(
            {
                "artifact_id": "pipeline-frame",
                "run_id": "pipeline-run",
                "checkpoint_id": "pipeline-checkpoint",
                "evaluation_id": "pipeline-evaluation",
                "status": "completed",
                "kind": "frame",
                "role": "rgb_array_playback_frame",
                "path": frame_path.name,
                "sha256": sha256_file(frame_path),
                "mime_type": "image/png",
            }
        )
        registry.transition_run("pipeline-run", "running")
        with pytest.raises(RegistryError, match="metrics"):
            registry.transition_run("pipeline-run", "completed")


def test_smoke_pipeline_completion_reconciles_full_provenance_graph(tmp_path: Path) -> None:
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        _populate_smoke_pipeline(registry, tmp_path)
        completed = registry.transition_run("pipeline-gate-run", "completed")
        assert completed["status"] == "completed"
        assert registry.assert_run_complete("pipeline-gate-run")["status"] == "completed"


def _tamper_manifest(registry: Registry, root: Path, *, field: str, value: object) -> None:
    manifest_path = root / "playback" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if field == "frame_sha256":
        manifest["frames"][0]["sha256"] = value
    else:
        manifest[field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    registry.connection.execute(
        "UPDATE artifacts SET sha256 = ?, bytes = ? WHERE artifact_id = ?",
        (
            sha256_file(manifest_path),
            manifest_path.stat().st_size,
            "pipeline-gate-manifest-artifact",
        ),
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE checkpoints SET available_bool = 0 "
                "WHERE checkpoint_id = 'pipeline-gate-checkpoint'"
            ),
            "checkpoint must be available",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE models SET available_bool = 0 WHERE model_id = 'pipeline-gate-model'"
            ),
            "model",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE models SET sha256 = ? WHERE model_id = 'pipeline-gate-model'",
                ("f" * 64,),
            ),
            "model SHA-256",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE evaluations SET artifact_ids_json = '[]' "
                "WHERE evaluation_id = 'pipeline-gate-evaluation'"
            ),
            "artifact_ids",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET role = 'evidence' "
                "WHERE artifact_id = 'pipeline-gate-evaluation-artifact'"
            ),
            "evaluation artifact",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET evaluation_id = NULL "
                "WHERE artifact_id = 'pipeline-gate-evaluation-artifact'"
            ),
            "evaluation artifact must link",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET role = 'evidence' "
                "WHERE artifact_id = 'pipeline-gate-manifest-artifact'"
            ),
            "playback manifest",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET role = 'generic_frame' "
                "WHERE artifact_id = 'pipeline-gate-frame-000000'"
            ),
            "rgb_array image",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET status = 'failed' "
                "WHERE artifact_id = 'pipeline-gate-frame-000000'"
            ),
            "playback frame",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET available_bool = 0 "
                "WHERE artifact_id = 'pipeline-gate-frame-000000'"
            ),
            "playback frame",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET immutable_bool = 0 "
                "WHERE artifact_id = 'pipeline-gate-frame-000000'"
            ),
            "playback frame",
        ),
        (
            lambda registry, _root: registry.connection.execute(
                "UPDATE artifacts SET model_id = NULL "
                "WHERE artifact_id = 'pipeline-gate-frame-000000'"
            ),
            "playback frame",
        ),
        (
            lambda registry, root: _tamper_manifest(registry, root, field="frame_count", value=2),
            "frame count",
        ),
        (
            lambda registry, root: _tamper_manifest(
                registry, root, field="frame_sha256", value="f" * 64
            ),
            "frame SHA-256",
        ),
    ],
)
def test_smoke_pipeline_completion_rejects_incomplete_provenance(
    tmp_path: Path, mutation: object, message: str
) -> None:
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        _populate_smoke_pipeline(registry, tmp_path)
        mutation(registry, tmp_path)  # type: ignore[operator]
        with pytest.raises(RegistryError, match=message):
            registry.transition_run("pipeline-gate-run", "completed")


def test_smoke_train_completion_rejects_metrics_checkpoint_mismatch(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "checkpoint.bin"
    checkpoint_path.write_bytes(b"checkpoint")
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text('{"type":"complete","status":"complete","step":2}\n', encoding="utf-8")
    record = _run("mismatched-training-run")
    record["spec"] = {**record["spec"], "profile": "smoke_train"}  # type: ignore[dict-item]
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        registry.create_run(record)
        registry.create_checkpoint(
            {
                "checkpoint_id": "mismatched-training-checkpoint",
                "run_id": "mismatched-training-run",
                "status": "completed",
                "step": 3,
                "training_complete": True,
                "path": checkpoint_path.name,
                "available": True,
                "sha256": sha256_file(checkpoint_path),
                "config_digest": record["config_digest"],
                "source_digest": record["source_digest"],
                "format": "binary",
            }
        )
        registry.create_artifact(
            {
                "artifact_id": "mismatched-metrics-artifact",
                "run_id": "mismatched-training-run",
                "status": "completed",
                "kind": "jsonl",
                "role": "training_metrics",
                "path": metrics_path.name,
                "sha256": sha256_file(metrics_path),
                "mime_type": "application/x-ndjson",
            }
        )
        registry.transition_run("mismatched-training-run", "running")
        with pytest.raises(RegistryError, match="metrics.*step|step.*metrics"):
            registry.transition_run("mismatched-training-run", "completed")


def test_unknown_fields_and_traversal_fail_closed(tmp_path: Path) -> None:
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        record = _run()
        record["surprise"] = True
        with pytest.raises(UnknownFieldError):
            registry.create_run(record)
        registry.create_run(_run())
        with pytest.raises(RegistryError, match="traversal|relative"):
            registry.create_artifact(
                {
                    "artifact_id": "fixture-artifact",
                    "run_id": "fixture-run",
                    "status": "completed",
                    "kind": "text",
                    "role": "fixture",
                    "path": "../outside.txt",
                    "sha256": _digest("b"),
                    "mime_type": "text/plain",
                }
            )


def test_hashes_and_completed_evidence_gate(tmp_path: Path) -> None:
    artifact_path = tmp_path / "evidence.txt"
    artifact_path.write_text("immutable evidence\n", encoding="utf-8")
    artifact_sha = sha256_file(artifact_path)
    checkpoint_path = tmp_path / "checkpoint.bin"
    checkpoint_path.write_bytes(b"checkpoint")
    checkpoint_sha = sha256_file(checkpoint_path)
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        registry.create_run(_run("complete-run"))
        registry.create_checkpoint(
            {
                "checkpoint_id": "complete-checkpoint",
                "run_id": "complete-run",
                "status": "completed",
                "step": 3,
                "training_complete": True,
                "path": "checkpoint.bin",
                "available": True,
                "sha256": checkpoint_sha,
                "config_digest": _run("complete-run")["config_digest"],
                "source_digest": _digest("a"),
            }
        )
        evaluation = registry.create_evaluation(
            {
                "evaluation_id": "complete-evaluation",
                "run_id": "complete-run",
                "checkpoint_id": "complete-checkpoint",
                "status": "completed",
                "policy": "checkpoint",
                "env_id": "Fixture-v0",
                "config_digest": _run("complete-run")["config_digest"],
                "source_digest": _digest("a"),
                "seed": 1000,
                "episode_seeds": [1000],
                "episodes": [
                    {
                        "episode": 1,
                        "seed": 1000,
                        "reward": 1.0,
                        "length": 2,
                        "terminated": True,
                        "truncated": False,
                    }
                ],
                "epsilon": 0.0,
                "device": "cpu",
                "aggregate": {"episodes": 1, "mean_reward": 1.0, "std_reward_population": 0.0},
                "reward_semantics": {"evaluation_reward_clipped": False},
                "runtime": {"python": "3.13"},
            }
        )
        registry.create_artifact(
            {
                "artifact_id": "complete-artifact",
                "run_id": "complete-run",
                "evaluation_id": evaluation["evaluation_id"],
                "status": "completed",
                "kind": "text",
                "role": "metrics",
                "path": "evidence.txt",
                "sha256": artifact_sha,
                "mime_type": "text/plain",
            }
        )
        registry.transition_run("complete-run", "running")
        completed = registry.transition_run("complete-run", "completed")
        assert completed["status"] == "completed"
        assert registry.assert_run_complete("complete-run")["status"] == "completed"
        with pytest.raises(RegistryError, match="SHA-256"):
            registry.create_artifact(
                {
                    "artifact_id": "bad-hash-artifact",
                    "run_id": "complete-run",
                    "status": "completed",
                    "kind": "text",
                    "role": "metrics",
                    "path": "evidence.txt",
                    "sha256": _digest("f"),
                    "mime_type": "text/plain",
                }
            )


def test_completed_run_without_evidence_is_rejected(tmp_path: Path) -> None:
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        record = _run("incomplete-run")
        registry.create_run(record)
        registry.transition_run("incomplete-run", "running")
        with pytest.raises(RegistryError, match="checkpoint"):
            registry.transition_run("incomplete-run", "completed")
