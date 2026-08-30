"""Truthful local playback for registered checkpoint frame artifacts.

Playback is deliberately conservative.  A checkpoint/model must be registered
and complete, its frame manifest must be registered, every frame must resolve
inside the local artifact root, and any recorded SHA-256 must match before
bytes are returned.  Missing or incomplete evidence becomes a gated state;
there is no synthetic frame fallback.
"""

from __future__ import annotations

import hashlib
import math
import mimetypes
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .checkpoint import load_checkpoint
from .config import AppConfig, load_config
from .env import make_env
from .io import atomic_write_json, canonical_json_hash, sha256_file
from .network import NatureCNN
from .runtime import resolve_device


class PlaybackError(RuntimeError):
    """Base error for playback lookup and integrity failures."""


class PlaybackNotFound(PlaybackError):
    """The requested model/checkpoint/frame is not registered."""


class PlaybackGated(PlaybackError):
    """A registered item exists but cannot truthfully be played yet."""


@dataclass(frozen=True, slots=True)
class FrameAsset:
    """Verified bytes for a registered rgb_array-derived frame artifact."""

    content: bytes
    media_type: str
    sha256: str
    frame_index: int
    width: int | None = None
    height: int | None = None


def _as_config(config: AppConfig | str | Path) -> AppConfig:
    if isinstance(config, AppConfig):
        config.validate()
        return config
    return load_config(config)


def _atomic_write_bytes(path: Path, content: bytes) -> Path:
    """Write one binary artifact beside its destination, then replace atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return path


def _encode_png(frame: Any) -> tuple[bytes, int, int]:
    """Encode one real RGB array without coercing invalid renderer output."""

    array = np.asarray(frame)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise PlaybackGated(
            "rgb_array rendering must return an HxWx3 uint8 frame; "
            f"received shape={array.shape!r}, dtype={array.dtype}"
        )
    height, width = int(array.shape[0]), int(array.shape[1])
    if height < 1 or width < 1:
        raise PlaybackGated("rgb_array rendering returned an empty frame")
    # OpenCV's PNG encoder expects BGR input. The conversion preserves the
    # renderer's RGB colours in the resulting browser-visible PNG.
    bgr = cv2.cvtColor(np.ascontiguousarray(array), cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(
        ".png",
        bgr,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not success:
        raise PlaybackGated("the real rgb_array frame could not be encoded as PNG")
    return encoded.tobytes(), width, height


def capture_checkpoint_playback(
    config: AppConfig | str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int | None = None,
    max_frames: int = 120,
    device: str | torch.device | None = "cpu",
) -> dict[str, Any]:
    """Capture a deterministic, bounded greedy episode as immutable PNG artifacts.

    The capture is fail-closed: the checkpoint must embed the active config and
    represent completed training, the environment must provide genuine
    ``rgb_array`` frames, and the destination must not already exist. Files are
    built in a sibling staging directory and published together only after the
    final manifest has been durably written.
    """

    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
        raise ValueError("max_frames must be a positive integer")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer")

    app_config = _as_config(config)
    episode_seed = app_config.evaluation.seed if seed is None else seed
    checkpoint_file = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {checkpoint_file}")
    checkpoint_digest = sha256_file(checkpoint_file)
    checkpoint_bytes = checkpoint_file.stat().st_size
    resolved_device = resolve_device(str(device) if device is not None else None)

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"playback output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}."))
    frames_dir = staging / "frames"
    frames_dir.mkdir()

    env = None
    try:
        env = make_env(
            app_config.environment,
            training=False,
            seed=episode_seed,
            render_mode="rgb_array",
        )
        if env.observation_space.shape is None or not hasattr(env.action_space, "n"):
            raise PlaybackGated(
                "checkpoint playback requires fixed observations and discrete actions"
            )
        network = NatureCNN(
            tuple(int(value) for value in env.observation_space.shape),
            int(env.action_space.n),
        ).to(resolved_device)
        checkpoint = load_checkpoint(
            checkpoint_file,
            online_network=network,
            map_location=resolved_device,
        )
        checkpoint_config = checkpoint.get("config")
        if checkpoint_config != app_config.to_dict():
            raise PlaybackGated("checkpoint config does not match the playback config")
        checkpoint_step = int(checkpoint.get("step", 0))
        checkpoint_status = str(checkpoint.get("extra", {}).get("status", "unknown"))
        training_complete = (
            checkpoint_status == "complete" and checkpoint_step >= app_config.training.total_steps
        )
        if not training_complete:
            raise PlaybackGated(
                "playback requires a complete training checkpoint; "
                f"received status={checkpoint_status!r}, step={checkpoint_step}"
            )
        network.eval()

        observation, _ = env.reset(seed=episode_seed)
        observation = np.asarray(observation)
        entries: list[dict[str, Any]] = []
        reward_total = 0.0
        terminated = False
        truncated = False
        for frame_index in range(max_frames):
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.uint8).to(resolved_device)
                action = int(network(tensor.unsqueeze(0)).argmax(dim=1).item())
            observation, reward, terminated, truncated, _ = env.step(action)
            observation = np.asarray(observation)
            reward_value = float(reward)
            if not math.isfinite(reward_value):
                raise PlaybackGated("playback environment returned a non-finite reward")
            reward_total += reward_value
            rendered = env.render()
            if rendered is None:
                raise PlaybackGated("environment did not return a real rgb_array frame")
            encoded, width, height = _encode_png(rendered)
            relative_path = Path("frames") / f"frame-{frame_index:06d}.png"
            frame_path = staging / relative_path
            _atomic_write_bytes(frame_path, encoded)
            entries.append(
                {
                    "index": frame_index,
                    "step": frame_index + 1,
                    "action": action,
                    "reward": reward_value,
                    "cumulative_reward": reward_total,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "path": relative_path.as_posix(),
                    "sha256": sha256_file(frame_path),
                    "bytes": frame_path.stat().st_size,
                    "mime": "image/png",
                    "width": width,
                    "height": height,
                }
            )
            if terminated or truncated:
                break

        full_episode = bool(terminated or truncated)
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "kind": "checkpoint_playback",
            "created_at": datetime.now(UTC).isoformat(),
            "policy": "greedy_checkpoint",
            "epsilon": 0.0,
            "env_id": app_config.environment.env_id,
            "render_mode": "rgb_array",
            "seed": episode_seed,
            "device": str(resolved_device),
            "config": app_config.to_dict(),
            "config_sha256": canonical_json_hash(app_config.to_dict()),
            "checkpoint_sha256": checkpoint_digest,
            "checkpoint_bytes": checkpoint_bytes,
            "checkpoint_step": checkpoint_step,
            "checkpoint_status": checkpoint_status,
            "checkpoint_training_complete": True,
            "max_frames": max_frames,
            "frame_count": len(entries),
            "steps": len(entries),
            "frames": entries,
            "total_reward": reward_total,
            "reward_semantics": "unclipped evaluation environment reward",
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "full_episode": full_episode,
            "partial": not full_episode,
            "stop_reason": (
                "terminated" if terminated else "truncated" if truncated else "max_frames_reached"
            ),
            "caveats": [
                "Playback is a seeded greedy-policy capture, not an interactive session.",
                "A max-frames stop is a partial episode and is not reported as completion.",
            ],
        }
        atomic_write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        if env is not None:
            env.close()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_jsonable(item) for item in value]
    return str(value)


def _record_value(record: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return default


def _find_record(registry: Any, identifier: str) -> dict[str, Any] | None:
    """Read a model/checkpoint, including the API's run-id compatibility seam."""

    for name in (
        "get_model",
        "get_checkpoint",
        "model",
        "checkpoint",
        "find_model",
        "find_checkpoint",
    ):
        method = getattr(registry, name, None)
        if callable(method):
            value = method(identifier)
            if value is not None:
                return _jsonable(value)
    for name in ("models", "checkpoints"):
        values = getattr(registry, name, None)
        if isinstance(values, Mapping):
            value = values.get(identifier)
            if value is not None:
                return _jsonable(value)
        elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
            for candidate in values:
                normalised = _jsonable(candidate)
                if (
                    isinstance(normalised, Mapping)
                    and str(
                        _record_value(
                            normalised,
                            "model_id",
                            "checkpoint_id",
                            "id",
                            default="",
                        )
                    )
                    == identifier
                ):
                    return dict(normalised)

    # The public API retains run-scoped playback aliases. Resolve those only
    # through registry relationships; never infer a model from filesystem
    # contents. Product completion gates currently permit one playable model
    # per run, while the stable model-id endpoint remains the canonical route.
    get_run = getattr(registry, "get_run", None)
    if callable(get_run) and get_run(identifier) is not None:
        for name in ("list_models", "list_checkpoints"):
            method = getattr(registry, name, None)
            if not callable(method):
                continue
            candidates = [_jsonable(value) for value in (method(identifier) or [])]
            playable = [
                value
                for value in candidates
                if isinstance(value, Mapping)
                and str(_record_value(value, "status", default="")).lower()
                in {"complete", "completed", "verified", "imported"}
            ]
            if playable:
                return dict(playable[-1])
    return None


def _resolve_under(root: Path, value: str | Path) -> Path:
    """Resolve an artifact path and reject traversal/symlink escapes."""

    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    root_resolved = root.expanduser().resolve()
    try:
        resolved = candidate.expanduser().resolve(strict=False)
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PlaybackGated("playback artifact is outside the local artifact root") from exc
    if candidate.is_symlink():
        raise PlaybackGated("symlink playback artifacts are not trusted")
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_path(value: Any) -> tuple[str | None, str | None, str | None]:
    """Extract path, digest, and MIME from an artifact reference."""

    if isinstance(value, Mapping):
        return (
            _record_value(value, "path", "relative_path", "artifact_path"),
            _record_value(value, "sha256", "hash", "digest"),
            _record_value(value, "mime", "mime_type", "media_type", "content_type"),
        )
    if isinstance(value, (str, Path)):
        return str(value), None, None
    return None, None, None


def _entry_value(entry: Mapping[str, Any], key: str) -> Any:
    """Read frame provenance from either the record or its metadata object."""

    if entry.get(key) is not None:
        return entry[key]
    metadata = entry.get("metadata")
    return metadata.get(key) if isinstance(metadata, Mapping) else None


class PlaybackService:
    """Serve only verified, registered frame artifacts for a model/checkpoint."""

    def __init__(self, *, registry: Any, artifact_root: str | Path = "data") -> None:
        self.registry = registry
        self.artifact_root = Path(artifact_root)

    def _record(self, identifier: str) -> dict[str, Any]:
        record = _find_record(self.registry, identifier)
        if record is None:
            raise PlaybackNotFound(f"model or checkpoint {identifier!r} is not registered")
        status = str(
            _record_value(record, "status", "checkpoint_status", default="complete")
        ).lower()
        if status not in {"complete", "completed", "verified", "imported"}:
            raise PlaybackGated(f"model {identifier!r} is not complete ({status})")
        training_complete = _record_value(record, "training_complete", "model_complete")
        if training_complete is False:
            raise PlaybackGated(f"model {identifier!r} is not a complete training checkpoint")
        return record

    @staticmethod
    def _frame_entries(record: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Extract an inline registered frame manifest from a record."""

        candidates: list[Any] = [
            _record_value(record, "frames", "playback_frames", "frame_artifacts"),
        ]
        playback = _record_value(record, "playback", "playback_manifest")
        if isinstance(playback, Mapping):
            candidates.extend(
                [
                    _record_value(playback, "frames", "frame_artifacts"),
                ]
            )
        elif isinstance(playback, (list, tuple)):
            candidates.append(playback)
        artifacts = _record_value(record, "artifacts")
        if isinstance(artifacts, Mapping):
            candidates.append(_record_value(artifacts, "frames", "playback_frames"))
        elif isinstance(artifacts, (list, tuple)):
            frame_artifacts = []
            for artifact in artifacts:
                if isinstance(artifact, Mapping) and str(
                    _record_value(artifact, "kind", "type", "role", default="")
                ).lower() in {"frame", "playback_frame", "rgb_array_frame"}:
                    frame_artifacts.append(artifact)
            candidates.append(frame_artifacts)
        for candidate in candidates:
            if isinstance(candidate, Mapping):
                # A single frame may be supplied as a mapping, while a manifest
                # often wraps entries under ``items``.
                candidate = _record_value(candidate, "items", "frames", default=candidate)
            if isinstance(candidate, (list, tuple)) and candidate:
                entries: list[dict[str, Any]] = []
                for index, item in enumerate(candidate):
                    path, digest, mime = _artifact_path(item)
                    if path is None:
                        continue
                    entry = dict(_jsonable(item)) if isinstance(item, Mapping) else {}
                    entry.setdefault("index", index)
                    entry["path"] = path
                    if digest:
                        entry["sha256"] = digest
                    if mime:
                        entry["mime"] = mime
                    entries.append(entry)
                if entries:
                    entries.sort(key=lambda item: int(item.get("index", 0)))
                    return entries
        return []

    def _entries(self, identifier: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        record = self._record(identifier)
        entries = self._frame_entries(record)
        if not entries:
            # The registry keeps artifacts as immutable first-class records.
            # Resolve frame artifacts through that query rather than scanning
            # the filesystem (which would make unregistered files playable).
            list_artifacts = getattr(self.registry, "list_artifacts", None)
            if callable(list_artifacts):
                run_id = _record_value(record, "run_id")
                artifacts = list_artifacts(run_id) if run_id is not None else list_artifacts()
                candidate_ids = {
                    str(
                        _record_value(
                            record,
                            "model_id",
                            "checkpoint_id",
                            "id",
                            default=identifier,
                        )
                    ),
                    identifier,
                }
                expected_model_id = _record_value(record, "model_id")
                expected_checkpoint_id = _record_value(record, "checkpoint_id")
                filtered: list[dict[str, Any]] = []
                for artifact in artifacts or []:
                    item = _jsonable(artifact)
                    if not isinstance(item, Mapping):
                        continue
                    kind_values = {
                        str(_record_value(item, key, default="")).lower()
                        for key in ("kind", "type", "role")
                    }
                    linked = {
                        str(value)
                        for value in (
                            _record_value(item, "model_id"),
                            _record_value(item, "checkpoint_id"),
                        )
                        if value is not None
                    }
                    if not kind_values.intersection({"frame", "playback_frame", "rgb_array_frame"}):
                        continue
                    if (
                        str(_record_value(item, "status", default="")).lower() != "completed"
                        or _record_value(item, "available") is not True
                        or _record_value(item, "immutable") is not True
                    ):
                        continue
                    if expected_model_id is not None and str(
                        _record_value(item, "model_id", default="")
                    ) != str(expected_model_id):
                        continue
                    if expected_checkpoint_id is not None and str(
                        _record_value(item, "checkpoint_id", default="")
                    ) != str(expected_checkpoint_id):
                        continue
                    if linked and not linked.intersection(candidate_ids):
                        continue
                    filtered.append(dict(item))
                entries = self._frame_entries({"frames": filtered})
        if not entries:
            raise PlaybackGated(f"model {identifier!r} has no registered rgb_array playback frames")
        return record, entries

    def manifest(self, identifier: str) -> dict[str, Any]:
        """Return a browser-safe manifest without leaking local absolute paths."""

        record, entries = self._entries(identifier)
        model_id = str(_record_value(record, "model_id", "checkpoint_id", "id", default=identifier))
        run_id = _record_value(record, "run_id")
        run_record = None
        get_run = getattr(self.registry, "get_run", None)
        if run_id is not None and callable(get_run):
            run_record = _jsonable(get_run(run_id))
        public_entries = []
        for position, entry in enumerate(entries):
            index = int(entry.get("index", position))
            path, digest, mime = _artifact_path(entry)
            if path is None:
                continue
            resolved = _resolve_under(self.artifact_root, path)
            if not resolved.is_file():
                raise PlaybackGated(f"registered playback frame is missing: {path}")
            expected = str(digest or "")
            actual = _sha256(resolved)
            if expected and expected != actual:
                raise PlaybackGated(f"playback frame hash mismatch at index {index}")
            public_entries.append(
                {
                    "index": index,
                    "url": f"/api/playback/{model_id}/frame/{index}",
                    "sha256": actual,
                    "bytes": resolved.stat().st_size,
                    "mime": (
                        mime or mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
                    ),
                    "width": _entry_value(entry, "width"),
                    "height": _entry_value(entry, "height"),
                    "action": _entry_value(entry, "action"),
                    "reward": _entry_value(entry, "reward"),
                    "terminated": _entry_value(entry, "terminated"),
                    "truncated": _entry_value(entry, "truncated"),
                }
            )
        if not public_entries:
            raise PlaybackGated(f"model {identifier!r} has no readable playback frames")
        return {
            "model_id": model_id,
            "checkpoint_id": _record_value(record, "checkpoint_id", default=model_id),
            "run_id": run_id,
            "policy": _record_value(record, "policy", "algorithm", default="dqn"),
            "environment": _record_value(
                record,
                "environment",
                "env_id",
                default=(
                    _record_value(run_record, "env_id") if isinstance(run_record, Mapping) else None
                ),
            ),
            "source_checkpoint_sha256": _record_value(
                record,
                "sha256",
                "checkpoint_sha256",
                "artifact_sha256",
            ),
            "frames": public_entries,
            "frame_count": len(public_entries),
            "gated": False,
            "caveats": [
                "Playback uses registered rgb_array artifacts from the local checkpoint.",
                "This is an evidence viewer, not an interactive environment reset service.",
            ],
        }

    def frame(self, identifier: str, frame_index: int) -> FrameAsset:
        """Read and hash one registered frame, never synthesizing output."""

        if frame_index < 0:
            raise PlaybackNotFound("frame index must be non-negative")
        _record, entries = self._entries(identifier)
        entry = next((item for item in entries if int(item.get("index", -1)) == frame_index), None)
        if entry is None:
            raise PlaybackNotFound(f"frame {frame_index} is not registered")
        path, expected, mime = _artifact_path(entry)
        if path is None:
            raise PlaybackGated(f"frame {frame_index} has no registered artifact path")
        resolved = _resolve_under(self.artifact_root, path)
        if not resolved.is_file():
            raise PlaybackNotFound(f"registered playback frame is missing: {path}")
        content = resolved.read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if expected and str(expected) != actual:
            raise PlaybackGated(f"playback frame hash mismatch at index {frame_index}")
        media_type = str(
            mime or mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        )
        if media_type not in {"image/png", "image/jpeg", "image/webp", "image/x-portable-pixmap"}:
            raise PlaybackGated("registered frame is not a supported image artifact")
        return FrameAsset(
            content=content,
            media_type=media_type,
            sha256=actual,
            frame_index=frame_index,
            width=_entry_value(entry, "width"),
            height=_entry_value(entry, "height"),
        )


__all__ = [
    "FrameAsset",
    "PlaybackError",
    "PlaybackGated",
    "PlaybackNotFound",
    "PlaybackService",
    "capture_checkpoint_playback",
]
