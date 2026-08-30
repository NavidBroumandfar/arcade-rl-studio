"""Playback integrity and truthful gating tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from arcade_rl.playback import PlaybackGated, PlaybackNotFound, PlaybackService


class PlaybackRegistry:
    def __init__(self, record: dict) -> None:
        self.models = {"model-1": record}

    def get_model(self, model_id: str) -> dict | None:
        return self.models.get(model_id)


class RunPlaybackRegistry(PlaybackRegistry):
    def get_run(self, run_id: str) -> dict | None:
        return {"run_id": run_id, "env_id": "ALE/Pong-v5"} if run_id == "run-1" else None

    def list_models(self, run_id: str) -> list[dict]:
        return list(self.models.values()) if run_id == "run-1" else []


class ArtifactPlaybackRegistry(PlaybackRegistry):
    def __init__(self, record: dict, artifacts: list[dict]) -> None:
        super().__init__(record)
        self.artifacts = artifacts

    def list_artifacts(self, run_id: str) -> list[dict]:
        return [artifact for artifact in self.artifacts if artifact.get("run_id") == run_id]


def test_playback_reads_only_registered_hashed_frame(tmp_path: Path) -> None:
    frame_path = tmp_path / "frame-000.png"
    frame_bytes = b"\x89PNG\r\nactual-rgb-array-frame"
    frame_path.write_bytes(frame_bytes)
    digest = hashlib.sha256(frame_bytes).hexdigest()
    registry = PlaybackRegistry(
        {
            "model_id": "model-1",
            "run_id": "run-1",
            "status": "completed",
            "training_complete": True,
            "frames": [
                {
                    "index": 0,
                    "path": "frame-000.png",
                    "sha256": digest,
                    "mime": "image/png",
                    "metadata": {"width": 160, "height": 210, "action": 2},
                }
            ],
        }
    )
    service = PlaybackService(registry=registry, artifact_root=tmp_path)

    manifest = service.manifest("model-1")
    assert manifest["frame_count"] == 1
    assert manifest["frames"][0]["width"] == 160
    assert manifest["frames"][0]["action"] == 2
    frame = service.frame("model-1", 0)
    assert frame.content == frame_bytes
    assert frame.sha256 == digest
    assert frame.width == 160


def test_playback_run_alias_resolves_only_through_registered_model(tmp_path: Path) -> None:
    frame_path = tmp_path / "frame-000.png"
    frame_bytes = b"\x89PNG\r\nregistered-frame"
    frame_path.write_bytes(frame_bytes)
    registry = RunPlaybackRegistry(
        {
            "model_id": "model-1",
            "run_id": "run-1",
            "status": "completed",
            "frames": [
                {
                    "index": 0,
                    "path": "frame-000.png",
                    "sha256": hashlib.sha256(frame_bytes).hexdigest(),
                    "mime": "image/png",
                }
            ],
        }
    )

    manifest = PlaybackService(registry=registry, artifact_root=tmp_path).manifest("run-1")

    assert manifest["model_id"] == "model-1"
    assert manifest["run_id"] == "run-1"
    assert manifest["environment"] == "ALE/Pong-v5"


def test_playback_gates_incomplete_or_missing_frame_without_faking_output(tmp_path: Path) -> None:
    incomplete = PlaybackRegistry(
        {"model_id": "model-1", "status": "running", "frames": [{"path": "never.png"}]}
    )
    with pytest.raises(PlaybackGated, match="not complete"):
        PlaybackService(registry=incomplete, artifact_root=tmp_path).manifest("model-1")

    no_frames = PlaybackRegistry(
        {"model_id": "model-1", "status": "completed", "training_complete": True}
    )
    with pytest.raises(PlaybackGated, match="no registered"):
        PlaybackService(registry=no_frames, artifact_root=tmp_path).manifest("model-1")


@pytest.mark.parametrize(
    "override",
    [
        {"status": "failed"},
        {"available": False},
        {"immutable": False},
        {"model_id": "other-model"},
        {"checkpoint_id": "other-checkpoint"},
    ],
)
def test_playback_rejects_untrusted_or_mislinked_registry_frames(
    tmp_path: Path, override: dict[str, object]
) -> None:
    frame_path = tmp_path / "frame.png"
    frame_path.write_bytes(b"\x89PNG\r\nregistered-frame")
    record = {
        "model_id": "model-1",
        "run_id": "run-1",
        "checkpoint_id": "checkpoint-1",
        "status": "completed",
        "training_complete": True,
    }
    artifact = {
        "artifact_id": "frame-1",
        "run_id": "run-1",
        "model_id": "model-1",
        "checkpoint_id": "checkpoint-1",
        "status": "completed",
        "available": True,
        "immutable": True,
        "kind": "frame",
        "role": "rgb_array_playback_frame",
        "path": "frame.png",
        "sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(),
        "mime_type": "image/png",
        **override,
    }
    service = PlaybackService(
        registry=ArtifactPlaybackRegistry(record, [artifact]), artifact_root=tmp_path
    )

    with pytest.raises(PlaybackGated, match="no registered"):
        service.manifest("model-1")


def test_playback_rejects_hash_mismatch_and_path_escape(tmp_path: Path) -> None:
    (tmp_path / "frame.png").write_bytes(b"real frame")
    mismatch = PlaybackRegistry(
        {
            "model_id": "model-1",
            "status": "completed",
            "training_complete": True,
            "frames": [{"index": 0, "path": "frame.png", "sha256": "0" * 64, "mime": "image/png"}],
        }
    )
    service = PlaybackService(registry=mismatch, artifact_root=tmp_path)
    with pytest.raises(PlaybackGated, match="hash mismatch"):
        service.frame("model-1", 0)

    escape = PlaybackRegistry(
        {
            "model_id": "model-1",
            "status": "completed",
            "training_complete": True,
            "frames": [{"index": 0, "path": "../frame.png", "mime": "image/png"}],
        }
    )
    with pytest.raises(PlaybackGated, match="outside"):
        PlaybackService(registry=escape, artifact_root=tmp_path).frame("model-1", 0)


def test_playback_missing_ids_and_frames_are_not_successes(tmp_path: Path) -> None:
    service = PlaybackService(registry=PlaybackRegistry({}), artifact_root=tmp_path)
    with pytest.raises(PlaybackNotFound):
        service.manifest("missing")
