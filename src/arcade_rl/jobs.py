"""Local, file-backed orchestration for bounded ArcadeRL runs.

The job manager deliberately exposes named profiles rather than arbitrary
commands.  Each run gets one child process, an ignored directory under
``data/jobs``, and atomically-written state.  The worker is responsible for
the ML operation; this module owns lifecycle, process, and artifact concerns.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .protocols import CHECKPOINT_EVALUATION_PROTOCOL, CHECKPOINT_EVALUATION_SEEDS

try:  # pragma: no cover - the supported local platforms are POSIX
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


ALLOWED_PROFILES = frozenset(
    {
        "preflight",
        "smoke_train",
        "random_evaluate",
        "smoke_pipeline",
        "pixel_catch_pipeline",
        "checkpoint_evaluate",
    }
)
TRAINING_PIPELINE_PROFILES = frozenset({"smoke_pipeline", "pixel_catch_pipeline"})
ACTIVE_STATUSES = frozenset({"pending", "running"})
TERMINAL_STATUSES = frozenset({"complete", "failed", "interrupted"})
RUN_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{2,63}$"
CHECKPOINT_ID_PATTERN = r"^[a-z0-9](?:[a-z0-9._-]{2,127})$"


class JobError(RuntimeError):
    """Base class for local job lifecycle errors."""


class UnknownProfileError(JobError, ValueError):
    """Raised when a profile is not in the production allowlist."""


class InvalidRunIdError(JobError, ValueError):
    """Raised when a run identifier could escape the per-run directory."""


class InvalidCheckpointIdError(JobError, ValueError):
    """Raised when a checkpoint identifier is not a safe registry ID."""


class ActiveRunError(JobError):
    """Raised when another run already owns the local worker slot."""


@dataclass(frozen=True, slots=True)
class ProfileSpec:
    """A closed worker profile definition."""

    name: str
    config: str = "configs/pong_smoke.toml"
    device: str = "cpu"
    max_steps: int | None = None
    episodes: int | None = None
    algorithm: str = "dqn"
    action_count: int = 6
    protocol: str | None = None
    episode_seeds: tuple[int, ...] = ()


PROFILE_SPECS: dict[str, ProfileSpec] = {
    "preflight": ProfileSpec("preflight"),
    "smoke_train": ProfileSpec("smoke_train", max_steps=128),
    "random_evaluate": ProfileSpec("random_evaluate", episodes=1),
    # The verification profile reaches the smoke config's explicit 256-step
    # ceiling, producing a complete (but not learning-grade) checkpoint.
    "smoke_pipeline": ProfileSpec("smoke_pipeline", max_steps=256, episodes=1),
    # PixelCatch is a dependency-free second adapter with the same raw-pixel
    # DQN and train -> checkpoint -> evaluation -> playback lifecycle.
    "pixel_catch_pipeline": ProfileSpec(
        "pixel_catch_pipeline",
        config="configs/pixel_catch_smoke.toml",
        max_steps=256,
        episodes=1,
        action_count=3,
    ),
    # This profile deliberately has no configurable evaluation knobs.  Its
    # fixed protocol makes repeated registered evaluations comparable and keeps
    # the public API from becoming an arbitrary inference runner.
    "checkpoint_evaluate": ProfileSpec(
        "checkpoint_evaluate",
        device="cpu",
        episodes=10,
        protocol=CHECKPOINT_EVALUATION_PROTOCOL,
        episode_seeds=CHECKPOINT_EVALUATION_SEEDS,
    ),
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _validate_profile(profile: str) -> ProfileSpec:
    if profile not in ALLOWED_PROFILES or profile not in PROFILE_SPECS:
        raise UnknownProfileError(
            f"unknown profile {profile!r}; allowed profiles: {', '.join(sorted(ALLOWED_PROFILES))}"
        )
    return PROFILE_SPECS[profile]


def _validated_request(profile: str, checkpoint_id: str | None) -> dict[str, Any]:
    """Validate the closed input contract shared by CLI, manager, and worker."""

    spec = _validate_profile(profile)
    if spec.protocol is None:
        if checkpoint_id is not None:
            raise JobError("checkpoint_id is only accepted for the checkpoint_evaluate profile")
        return {"profile": spec.name}
    if checkpoint_id is None:
        raise JobError("checkpoint_id is required for the checkpoint_evaluate profile")
    return {
        "profile": spec.name,
        "checkpoint_id": validate_checkpoint_id(checkpoint_id),
        "protocol": spec.protocol,
        "episode_seeds": list(spec.episode_seeds),
        "episodes": spec.episodes,
        "device": spec.device,
        "epsilon": 0.0,
    }


def validate_run_id(run_id: str) -> str:
    """Validate a run ID before it is used as a path component or argv value."""

    import re

    if not isinstance(run_id, str) or re.fullmatch(RUN_ID_PATTERN, run_id) is None:
        raise InvalidRunIdError(
            "run_id must contain 3-64 lowercase ASCII letters, digits, '_' or '-'; "
            "it must start with a letter or digit"
        )
    return run_id


def validate_checkpoint_id(checkpoint_id: str) -> str:
    """Validate a registry checkpoint ID before persisting or passing argv."""

    if (
        not isinstance(checkpoint_id, str)
        or re.fullmatch(CHECKPOINT_ID_PATTERN, checkpoint_id) is None
        or checkpoint_id in {".", ".."}
    ):
        raise InvalidCheckpointIdError(
            "checkpoint_id must contain 3-128 lowercase ASCII letters, digits, '.', '_' or '-'"
        )
    return checkpoint_id


def _new_run_id() -> str:
    return f"run-{datetime.now(UTC).strftime('%Y%m%dt%H%M%sz')}-{uuid.uuid4().hex[:10]}"


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write JSON through a same-directory temporary file and ``os.replace``."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a job JSON object and reject non-object payloads."""

    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise JobError(f"expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _safe_job_path(value: Any, *, field: str) -> str:
    """Normalize a persisted project-relative path and reject traversal."""

    raw = str(value)
    candidate = Path(raw)
    if (
        not raw
        or "\x00" in raw
        or "\\" in raw
        or candidate.is_absolute()
        or ".." in candidate.parts
    ):
        raise JobError(f"{field} must be a safe project-relative path")
    return candidate.as_posix()


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pid_matches_worker(
    pid: int | None,
    run_id: str,
    expected_command: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Guard reconciliation and cancellation against an unrelated reused PID."""

    if not _pid_alive(pid):
        return False
    result = subprocess.run(
        ["ps", "-ww", "-p", str(pid), "-o", "command="],
        check=False,
        capture_output=True,
        text=True,
    )
    command = result.stdout if result.returncode == 0 else ""
    try:
        actual = shlex.split(command)
    except ValueError:
        return False
    if expected_command is not None:
        expected = [str(value) for value in expected_command]
        if not expected or not actual:
            return False
        actual_launcher = Path(actual[0]).name.lower()
        expected_launcher = Path(expected[0]).name.lower()
        python_launchers = ("python", "python3")
        return (
            any(actual_launcher.startswith(name) for name in python_launchers)
            and any(expected_launcher.startswith(name) for name in python_launchers)
            and actual[1:] == expected[1:]
        )
    return any(
        actual[index : index + 2] == ["-m", "arcade_rl.worker"] for index in range(len(actual))
    ) and any(actual[index : index + 2] == ["--run-id", run_id] for index in range(len(actual)))


@dataclass(slots=True)
class RunRecord:
    """Serializable lifecycle state for one worker process."""

    run_id: str
    profile: str
    status: str
    run_dir: str
    created_at: str
    updated_at: str
    pid: int | None = None
    return_code: int | None = None
    reason: str | None = None
    command: list[str] = field(default_factory=list)
    result_path: str | None = None
    stdout_path: str | None = None
    stderr_path: str | None = None
    artifacts: dict[str, dict[str, str | None]] = field(default_factory=dict)
    # Request is the validated immutable input envelope used to construct the
    # worker argv.  Older state files omit it and remain readable.
    request: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = {
            "run_id": self.run_id,
            "profile": self.profile,
            "status": self.status,
            "run_dir": self.run_dir,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "pid": self.pid,
            "return_code": self.return_code,
            "reason": self.reason,
            "command": list(self.command),
            "result_path": self.result_path,
            "stdout_path": self.stdout_path,
            "stderr_path": self.stderr_path,
            "artifacts": dict(self.artifacts),
            "request": dict(self.request),
        }
        # Keep the most useful selector discoverable to older tooling that
        # knows only the state-file shape, while the request object remains
        # canonical for validation and worker identity.
        if "checkpoint_id" in self.request:
            value["checkpoint_id"] = self.request["checkpoint_id"]
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RunRecord:
        run_id = validate_run_id(str(value["run_id"]))
        profile = str(value["profile"])
        _validate_profile(profile)
        status = str(value["status"])
        if status not in ACTIVE_STATUSES | TERMINAL_STATUSES:
            raise JobError(f"invalid job status: {status!r}")
        run_dir = _safe_job_path(value["run_dir"], field="run_dir")
        run_dir_path = Path(run_dir)
        state_paths: dict[str, str | None] = {}
        for field_name in ("result_path", "stdout_path", "stderr_path"):
            raw = value.get(field_name)
            if raw in {None, ""}:
                state_paths[field_name] = None
                continue
            normalized = _safe_job_path(raw, field=field_name)
            if not Path(normalized).is_relative_to(run_dir_path):
                raise JobError(f"{field_name} must stay inside run_dir")
            state_paths[field_name] = normalized
        raw_artifacts = value.get("artifacts", {})
        if not isinstance(raw_artifacts, Mapping):
            raise JobError("artifacts must be an object")
        artifacts: dict[str, dict[str, str | None]] = {}
        for name, item in raw_artifacts.items():
            if not isinstance(item, Mapping):
                raise JobError("artifact state entries must be objects")
            artifact_path = item.get("path")
            artifacts[str(name)] = {
                "path": (
                    _safe_job_path(artifact_path, field=f"artifacts.{name}.path")
                    if artifact_path
                    else None
                ),
                "sha256": (str(item.get("sha256")) if item.get("sha256") else None),
            }
        raw_request = value.get("request", {})
        if raw_request is None or raw_request == "":
            raw_request = {}
        if not isinstance(raw_request, Mapping):
            raise JobError("request must be an object")
        request = {str(key): item for key, item in raw_request.items()}
        # Accept a selector written by an older producer and fold it into the
        # canonical request envelope without changing existing state files.
        if "checkpoint_id" not in request and value.get("checkpoint_id") is not None:
            request["checkpoint_id"] = value.get("checkpoint_id")
        if request.get("profile") not in {None, profile}:
            raise JobError("job request profile does not match state profile")
        if profile == "checkpoint_evaluate":
            request_checkpoint_id = request.get("checkpoint_id")
            if request_checkpoint_id is None:
                raise JobError("checkpoint_evaluate state is missing checkpoint_id request")
            request_checkpoint_id = validate_checkpoint_id(str(request_checkpoint_id))
            expected_request = _validated_request(profile, request_checkpoint_id)
            if request != expected_request:
                raise JobError("checkpoint_evaluate state request does not match fixed protocol")
        elif request:
            expected_request = _validated_request(profile, None)
            if request != expected_request:
                raise JobError("job state request does not match its named profile")
        return cls(
            run_id=run_id,
            profile=profile,
            status=status,
            run_dir=run_dir,
            created_at=str(value["created_at"]),
            updated_at=str(value["updated_at"]),
            pid=int(value["pid"]) if value.get("pid") is not None else None,
            return_code=(
                int(value["return_code"]) if value.get("return_code") is not None else None
            ),
            reason=str(value["reason"]) if value.get("reason") is not None else None,
            command=[str(item) for item in value.get("command", [])],
            result_path=state_paths["result_path"],
            stdout_path=state_paths["stdout_path"],
            stderr_path=state_paths["stderr_path"],
            artifacts=artifacts,
            request=request,
        )


class _RegistryAdapter:
    """Small compatibility seam for the project Registry under construction.

    The local state file remains authoritative while the Registry API settles.
    Once available, common record/upsert method names are supported without
    making the worker lifecycle depend on an uncommitted interface.
    """

    def __init__(self, root: Path, registry: Any | None = None) -> None:
        self.root = root
        self._digest_cache: dict[str, str] = {}
        self.last_error: str | None = None
        self._owns_registry = registry is None
        self.authoritative = registry is not None
        if registry is None:
            loaded, authoritative, error = self._load(root)
            self.registry = loaded
            self.authoritative = authoritative
            self.last_error = error
        else:
            self.registry = registry

    def close(self) -> None:
        """Close a registry created by this adapter, never an injected one."""

        if not self._owns_registry or self.registry is None:
            return
        close = getattr(self.registry, "close", None)
        if callable(close):
            close()
        self.registry = None

    @staticmethod
    def _load(root: Path) -> tuple[Any | None, bool, str | None]:
        try:
            from .registry import Registry  # type: ignore[import-not-found]
        except ImportError:
            return None, False, None
        last_error: str | None = None
        for candidate in (root / "data" / "arcade_rl.sqlite3",):
            try:
                return Registry(candidate, project_root=root), True, None
            except TypeError:
                continue
            except Exception as exc:
                last_error = f"Registry initialization failed: {exc}"
                break
        return None, True, last_error or "Registry could not be initialized"

    def sync(self, record: RunRecord) -> None:
        if self.registry is None:
            if self.authoritative:
                raise JobError(self.last_error or "Registry is unavailable")
            return
        if callable(getattr(self.registry, "get_run", None)) and callable(
            getattr(self.registry, "transition_run", None)
        ):
            self._sync_sqlite(record)
            return
        payload = record.to_dict()
        method_names = ["upsert_run", "record_run", "register_run", "save_run"]
        if record.status == "pending":
            method_names.append("create_run")
        else:
            method_names.append("update_run")
        for method_name in method_names:
            method = getattr(self.registry, method_name, None)
            if not callable(method):
                continue
            try:
                method(payload)
            except TypeError:
                try:
                    method(record.run_id, payload)
                except Exception as exc:
                    self.last_error = f"Registry.{method_name} failed: {exc}"
                    raise JobError(self.last_error) from exc
            except Exception as exc:
                self.last_error = f"Registry.{method_name} failed: {exc}"
                raise JobError(self.last_error) from exc
            return
        self.last_error = "Registry exposes no supported run lifecycle method"
        raise JobError(self.last_error)

    def _sync_sqlite(self, record: RunRecord) -> None:
        """Map operational state to the Registry's evidence-aware lifecycle."""

        status_map = {
            "pending": "planned",
            "running": "running",
            "complete": "completed",
            "failed": "failed",
            "interrupted": "interrupted",
        }
        desired = status_map[record.status]
        existing = self.registry.get_run(record.run_id)
        if existing is None:
            if desired != "planned":
                raise JobError(
                    f"Registry has no planned row for terminal/run transition {record.run_id}"
                )
            self.registry.create_run(self._sqlite_run_payload(record))
            return
        current = str(existing.get("status"))
        if current == desired:
            return
        if desired == "completed":
            with self.registry.transaction():
                completion = self._ingest_completed(record, existing)
                self.registry.transition_run(
                    record.run_id,
                    desired,
                    reason=record.reason or f"worker state: {record.status}",
                    metadata={
                        "pid": record.pid,
                        "return_code": record.return_code,
                        **completion,
                    },
                    expected_status=current,
                )
            return
        self.registry.transition_run(
            record.run_id,
            desired,
            reason=record.reason or f"worker state: {record.status}",
            metadata={"pid": record.pid, "return_code": record.return_code},
            expected_status=current,
        )

    def _sqlite_run_payload(self, record: RunRecord) -> dict[str, Any]:
        """Build the strict, digest-backed record required by Registry.create_run."""

        from .config import load_config
        from .registry import json_digest, safe_relative_path
        from .runtime import version_manifest

        spec = PROFILE_SPECS[record.profile]
        target_run: Mapping[str, Any] | None = None
        target_checkpoint: Mapping[str, Any] | None = None
        target_action: dict[str, Any] | None = None
        target_checkpoint_id = record.request.get("checkpoint_id")
        if record.profile == "checkpoint_evaluate":
            if not isinstance(target_checkpoint_id, str):
                raise JobError("checkpoint_evaluate request is missing checkpoint_id")
            target_checkpoint_id = validate_checkpoint_id(target_checkpoint_id)
            target_checkpoint = self.registry.get_checkpoint(target_checkpoint_id)
            if not isinstance(target_checkpoint, Mapping):
                raise JobError(f"registered checkpoint not found: {target_checkpoint_id}")
            target_run_id = target_checkpoint.get("run_id")
            if not isinstance(target_run_id, str):
                raise JobError("registered checkpoint is missing its run_id")
            target_run = self.registry.get_run(target_run_id)
            if not isinstance(target_run, Mapping):
                raise JobError(f"registered checkpoint target run not found: {target_run_id}")
            target_spec = target_run.get("spec")
            target_config = target_spec.get("config") if isinstance(target_spec, Mapping) else None
            if not isinstance(target_config, str):
                raise JobError(
                    "registered checkpoint run is missing a project-relative config path"
                )
            try:
                config_relative = safe_relative_path(target_config, field="run.spec.config")
            except Exception as exc:
                raise JobError(str(exc)) from exc
            config_path = self.root / config_relative
            target_environment = (
                target_spec.get("environment") if isinstance(target_spec, Mapping) else None
            )
            action = (
                target_environment.get("action")
                if isinstance(target_environment, Mapping)
                else None
            )
            if (
                not isinstance(action, Mapping)
                or action.get("type") != "Discrete"
                or isinstance(action.get("n"), bool)
                or not isinstance(action.get("n"), int)
                or action["n"] < 1
            ):
                raise JobError("registered checkpoint run is missing a valid Discrete action spec")
            target_action = {"type": "Discrete", "n": action["n"]}
        else:
            config_path = self.root / spec.config
        config = load_config(config_path).to_dict()
        config_digest = json_digest(config)
        if target_checkpoint is not None:
            expected_config_digest = target_checkpoint.get("config_digest")
            if expected_config_digest is not None and expected_config_digest != config_digest:
                raise JobError("registered checkpoint config digest does not match its config file")
        if (
            target_run is not None
            and target_run.get("config_digest") is not None
            and target_run.get("config_digest") != config_digest
        ):
            raise JobError("registered checkpoint run config digest does not match its config file")
        source_digest = self._source_digest()
        source_state = self._source_state(source_digest)
        runtime = {
            **version_manifest(spec.device),
            "orchestrator": "local-subprocess",
            "source_state": source_state,
        }
        runtime_digest = self._json_digest(runtime)
        record_spec: dict[str, Any] = {
            "profile": record.profile,
            "config": config_path.resolve().relative_to(self.root.resolve()).as_posix(),
            "configuration": config,
            "environment": {
                "id": config["environment"]["env_id"],
                "preprocessing": config["environment"],
                "observation": {
                    "shape": [
                        config["environment"]["frame_stack"],
                        config["environment"]["screen_size"],
                        config["environment"]["screen_size"],
                    ],
                    "dtype": "uint8",
                },
                "action": target_action or {"type": "Discrete", "n": spec.action_count},
            },
            "reward_semantics": {
                "training": "sign-clipped" if config["environment"]["clip_reward"] else "raw",
                "evaluation": "raw environment return",
            },
            "run_dir": record.run_dir,
            "max_steps": spec.max_steps,
            "episodes": spec.episodes,
            "configured_steps": config["training"]["total_steps"],
            "replay_state_serialized": False,
            "emulator_state_serialized": False,
        }
        if spec.protocol is not None:
            record_spec.update(
                {
                    "protocol": spec.protocol,
                    "episode_seeds": list(spec.episode_seeds),
                    "target_checkpoint_id": target_checkpoint_id,
                    "target_run_id": target_run.get("run_id") if target_run is not None else None,
                    "target_checkpoint_source_digest": (
                        target_checkpoint.get("source_digest")
                        if target_checkpoint is not None
                        else None
                    ),
                }
            )
        return {
            "run_id": record.run_id,
            "algorithm": spec.algorithm,
            "env_id": config["environment"]["env_id"],
            "status": "planned",
            "seed": (spec.episode_seeds[0] if spec.episode_seeds else config["training"]["seed"]),
            "device": spec.device,
            "spec": record_spec,
            "config_digest": config_digest,
            "source_digest": source_digest,
            "runtime_digest": runtime_digest,
            "runtime": runtime,
            "command": self._portable_command(record),
            "started_at": record.created_at,
            "parent_run_id": target_run.get("run_id") if target_run is not None else None,
            "warm_restart": False,
            "continuous_claim_allowed": True,
            "claim": {"status": "not_a_learning_claim"},
            "limitations": [
                (
                    "fixed greedy checkpoint evaluation protocol; results are descriptive"
                    if spec.protocol is not None
                    else "bounded local verification profile"
                ),
                "smoke output is not a learning-quality claim",
            ],
            "notes": {"pid": record.pid},
        }

    def _portable_command(self, record: RunRecord) -> str:
        """Preserve executed argv without publishing machine-specific roots."""

        normalized: list[str] = []
        for index, value in enumerate(record.command):
            if index == 0:
                normalized.append("python")
                continue
            candidate = Path(value)
            if candidate.is_absolute():
                try:
                    normalized.append(candidate.resolve().relative_to(self.root).as_posix())
                    continue
                except ValueError:
                    pass
            normalized.append(value)
        return " ".join(normalized)

    def _source_state(self, source_digest: str) -> dict[str, Any]:
        """Describe the independent working tree without pretending it has a commit."""

        def git(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", *args],
                cwd=self.root,
                check=False,
                capture_output=True,
                text=True,
            )

        try:
            head = git("rev-parse", "--verify", "HEAD")
            status = git("status", "--porcelain", "--untracked-files=normal")
        except FileNotFoundError:
            return {
                "git_revision": None,
                "git_available": False,
                "unborn": None,
                "dirty": None,
                "state": "packaged_image_without_git_metadata",
                "tree_digest": source_digest,
            }
        return {
            "git_revision": head.stdout.strip() if head.returncode == 0 else None,
            "git_available": True,
            "unborn": head.returncode != 0,
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
            "state": "working_tree",
            "tree_digest": source_digest,
        }

    def _file_digest(self, path: Path) -> str:
        key = str(path.resolve())
        if key not in self._digest_cache:
            self._digest_cache[key] = _sha256(path)
        return self._digest_cache[key]

    def _source_digest(self) -> str:
        import hashlib

        digest = hashlib.sha256()
        candidates = [path for path in (self.root / "pyproject.toml",) if path.is_file()]
        for source_dir in (self.root / "src", self.root / "configs"):
            candidates.extend(
                item
                for item in source_dir.rglob("*")
                if item.is_file()
                and "__pycache__" not in item.parts
                and item.suffix in {".css", ".html", ".js", ".py", ".toml"}
            )
        for path in sorted(candidates):
            digest.update(path.relative_to(self.root).as_posix().encode("utf-8"))
            digest.update(b"\0")
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()

    def _register_result_artifact(
        self,
        *,
        run_id: str,
        artifact_id: str,
        reference: Mapping[str, Any],
        kind: str,
        role: str,
        mime_type: str,
        checkpoint_id: str | None = None,
        evaluation_id: str | None = None,
        model_id: str | None = None,
    ) -> None:
        path, resolved_path = self._resolve_artifact_path(
            reference.get("path"), field=f"{role}.path"
        )
        sha256 = str(reference.get("sha256", ""))
        if not sha256:
            raise JobError(f"{role} artifact requires path and SHA-256")
        if self.registry.get_artifact(artifact_id) is not None:
            return
        self.registry.create_artifact(
            {
                "artifact_id": artifact_id,
                "run_id": run_id,
                "checkpoint_id": checkpoint_id,
                "evaluation_id": evaluation_id,
                "model_id": model_id,
                "status": "completed",
                "kind": kind,
                "role": role,
                "path": path,
                "available": True,
                "sha256": sha256,
                "bytes": resolved_path.stat().st_size,
                "mime_type": mime_type,
                "immutable": True,
                "metadata": {},
            }
        )

    def _resolve_artifact_path(self, value: Any, *, field: str) -> tuple[str, Path]:
        """Resolve a worker reference underneath the project before any I/O."""

        from .registry import safe_relative_path

        try:
            relative = safe_relative_path(value, field=field)
        except Exception as exc:
            raise JobError(str(exc)) from exc
        candidate = (self.root / relative).resolve()
        try:
            candidate.relative_to(self.root.resolve())
        except ValueError as exc:
            raise JobError(f"{field} resolves outside the project root") from exc
        if not candidate.is_file():
            raise JobError(f"{field} does not reference a file")
        return relative, candidate

    def _ingest_preflight(
        self,
        record: RunRecord,
        result: Mapping[str, Any],
        artifacts: Mapping[str, Any],
    ) -> dict[str, Any]:
        preflight = result.get("preflight")
        reference = artifacts.get("preflight")
        if not isinstance(preflight, Mapping) or not isinstance(reference, Mapping):
            raise JobError("completed preflight requires structured evidence")
        self._register_result_artifact(
            run_id=record.run_id,
            artifact_id=f"{record.run_id}-preflight-artifact",
            reference=reference,
            kind="json",
            role="preflight",
            mime_type="application/json",
        )
        return {
            "env_id": preflight.get("env_id"),
            "action_space": preflight.get("action_space"),
            "observation_space": preflight.get("observation_space"),
        }

    @staticmethod
    def _evaluation_ledger(
        evaluation: Mapping[str, Any], *, label: str
    ) -> tuple[list[int], list[dict[str, Any]], Mapping[str, Any]]:
        """Validate an engine evaluation's explicit seed/episode ledger.

        The engine now emits both an ordered ``episode_seeds`` envelope and a
        seed on every raw episode.  Reading either only for backwards
        compatibility is safe; manufacturing a range from a base seed would
        hide a malformed or reordered evaluation, so it is intentionally not
        done here.
        """

        raw_episodes = evaluation.get("episodes")
        aggregate = evaluation.get("aggregate")
        if not isinstance(raw_episodes, list) or not raw_episodes:
            raise JobError(f"{label} evaluation requires raw episodes")
        if not isinstance(aggregate, Mapping):
            raise JobError(f"{label} evaluation requires aggregate statistics")

        raw_seeds = evaluation.get("episode_seeds")
        if raw_seeds is None:
            raw_seeds = [
                item.get("seed") if isinstance(item, Mapping) else None for item in raw_episodes
            ]
        if not isinstance(raw_seeds, list) or not raw_seeds:
            raise JobError(f"{label} evaluation requires explicit episode_seeds")
        if len(raw_seeds) != len(raw_episodes):
            raise JobError(f"{label} episode_seeds do not match raw episode count")
        if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in raw_seeds):
            raise JobError(f"{label} episode_seeds must contain integers")
        if len(set(raw_seeds)) != len(raw_seeds):
            raise JobError(f"{label} episode_seeds must be unique")

        normalized: list[dict[str, Any]] = []
        for expected_episode, (raw_episode, expected_seed) in enumerate(
            zip(raw_episodes, raw_seeds, strict=True), start=1
        ):
            if not isinstance(raw_episode, Mapping):
                raise JobError(f"{label} evaluation episode must be an object")
            episode = dict(raw_episode)
            if episode.get("episode") != expected_episode:
                raise JobError(f"{label} evaluation episode numbers must be contiguous")
            if episode.get("seed") is not None and episode.get("seed") != expected_seed:
                raise JobError(f"{label} episode seed does not match episode_seeds")
            # If an older engine emitted the top-level explicit sequence but
            # omitted the duplicated per-episode field, carry that explicit
            # value through; this is not inferred from a base seed.
            episode["seed"] = expected_seed
            normalized.append(episode)
        return list(raw_seeds), normalized, aggregate

    def _ingest_random_evaluation(
        self,
        record: RunRecord,
        run: Mapping[str, Any],
        result: Mapping[str, Any],
        artifacts: Mapping[str, Any],
    ) -> dict[str, Any]:
        evaluation = result.get("evaluation")
        reference = artifacts.get("evaluation")
        if not isinstance(evaluation, Mapping) or not isinstance(reference, Mapping):
            raise JobError("completed random profile requires evaluation evidence")
        episode_seeds, normalized, aggregate = self._evaluation_ledger(evaluation, label="random")
        base_seed = episode_seeds[0]
        evaluation_id = f"{record.run_id}-evaluation"
        artifact_id = f"{record.run_id}-evaluation-artifact"
        if self.registry.get_evaluation(evaluation_id) is None:
            self.registry.create_evaluation(
                {
                    "evaluation_id": evaluation_id,
                    "run_id": record.run_id,
                    "checkpoint_id": None,
                    "status": "completed",
                    "policy": "random",
                    "env_id": str(evaluation.get("env_id", run["env_id"])),
                    "config_digest": str(run["config_digest"]),
                    "source_digest": str(run["source_digest"]),
                    "seed": base_seed,
                    "episode_seeds": episode_seeds,
                    "episodes": normalized,
                    "episodes_requested": len(normalized),
                    "episodes_completed": len(normalized),
                    "epsilon": 0.0,
                    "device": str(evaluation.get("device", "cpu-environment")),
                    "aggregate": dict(aggregate),
                    "reward_semantics": {
                        "evaluation_reward_clipped": False,
                        "statistics": "population SD (ddof=0)",
                    },
                    "runtime": dict(evaluation.get("runtime_versions", {})),
                    "command": self._portable_command(record),
                    "limitations": [
                        "single seeded random-policy evaluation",
                        "verification profile, not a learning claim",
                    ],
                    "artifact_ids": [artifact_id],
                }
            )
        self._register_result_artifact(
            run_id=record.run_id,
            artifact_id=artifact_id,
            reference=reference,
            kind="json",
            role="evaluation",
            mime_type="application/json",
            evaluation_id=evaluation_id,
        )
        return {"evaluation_id": evaluation_id, "episodes": len(normalized)}

    def _ingest_registered_evaluation(
        self,
        record: RunRecord,
        run: Mapping[str, Any],
        result: Mapping[str, Any],
        artifacts: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate and register a cross-run checkpoint evaluation.

        The evaluation keeps its own execution lifecycle run while linking the
        checkpoint and model from the target training run.  Both this producer
        and the registry completion gate reconcile that cross-run provenance.
        """

        evaluation = result.get("evaluation")
        reference = artifacts.get("evaluation")
        if not isinstance(evaluation, Mapping) or not isinstance(reference, Mapping):
            raise JobError("completed checkpoint_evaluate requires evaluation evidence")
        target_checkpoint_id = result.get("checkpoint_id") or evaluation.get("checkpoint_id")
        if not isinstance(target_checkpoint_id, str):
            raise JobError("checkpoint_evaluate result is missing checkpoint_id")
        target_checkpoint_id = validate_checkpoint_id(target_checkpoint_id)
        target_checkpoint = self.registry.get_checkpoint(target_checkpoint_id)
        if not isinstance(target_checkpoint, Mapping):
            raise JobError(f"registered checkpoint not found: {target_checkpoint_id}")
        target_run_id = target_checkpoint.get("run_id")
        if not isinstance(target_run_id, str):
            raise JobError("registered checkpoint is missing its target run")
        target_run = self.registry.get_run(target_run_id)
        if not isinstance(target_run, Mapping):
            raise JobError(f"registered checkpoint target run not found: {target_run_id}")
        if target_checkpoint.get("status") not in {"completed", "imported"}:
            raise JobError("checkpoint_evaluate requires a completed or imported checkpoint")
        if target_checkpoint.get("available") is not True:
            raise JobError("checkpoint_evaluate requires an available checkpoint")
        checkpoint_path, resolved_checkpoint = self._resolve_artifact_path(
            target_checkpoint.get("path"), field="checkpoint.path"
        )
        checkpoint_sha = str(target_checkpoint.get("sha256", ""))
        if not checkpoint_sha or _sha256(resolved_checkpoint) != checkpoint_sha:
            raise JobError("registered checkpoint SHA-256 does not match file bytes")
        expected_bytes = target_checkpoint.get("bytes")
        if expected_bytes is not None and int(expected_bytes) != resolved_checkpoint.stat().st_size:
            raise JobError("registered checkpoint byte count does not match file")

        # Resolve the model through the registry as well.  A model record is
        # the stable product identity used by playback/API consumers; the
        # evaluator still reads only the registered checkpoint path.
        models = self.registry.list_models(target_run_id)
        matching_models = [
            item
            for item in models
            if isinstance(item, Mapping) and item.get("checkpoint_id") == target_checkpoint_id
        ]
        if len(matching_models) != 1:
            raise JobError("checkpoint_evaluate requires exactly one registered model")
        model = matching_models[0]
        if model.get("status") not in {"completed", "imported"}:
            raise JobError("checkpoint_evaluate requires a completed or imported model")
        if model.get("path") is not None and model.get("path") != checkpoint_path:
            raise JobError("registered model path does not match checkpoint path")
        if model.get("sha256") is not None and model.get("sha256") != checkpoint_sha:
            raise JobError("registered model SHA-256 does not match checkpoint")

        episode_seeds, normalized, aggregate = self._evaluation_ledger(
            evaluation, label="checkpoint"
        )
        if episode_seeds != list(PROFILE_SPECS[record.profile].episode_seeds):
            raise JobError("checkpoint_evaluate episode seeds do not match its fixed protocol")
        if evaluation.get("epsilon") != 0.0:
            raise JobError("checkpoint_evaluate requires epsilon=0")
        if evaluation.get("policy") not in {None, "checkpoint"}:
            raise JobError("checkpoint_evaluate requires checkpoint policy")

        config_digest = target_checkpoint.get("config_digest") or target_run.get("config_digest")
        if not isinstance(config_digest, str) or not config_digest:
            raise JobError("checkpoint_evaluate target is missing config digest")
        evaluation_id = f"{record.run_id}-evaluation"
        artifact_id = f"{record.run_id}-evaluation-artifact"
        evaluation_record = {
            "evaluation_id": evaluation_id,
            "run_id": record.run_id,
            "checkpoint_id": target_checkpoint_id,
            "status": "completed",
            "policy": "checkpoint",
            "env_id": str(evaluation.get("env_id", target_run.get("env_id", ""))),
            "config_digest": config_digest,
            "source_digest": str(run["source_digest"]),
            "seed": episode_seeds[0],
            "episode_seeds": episode_seeds,
            "episodes": normalized,
            "episodes_requested": len(normalized),
            "episodes_completed": len(normalized),
            "epsilon": 0.0,
            "device": "cpu",
            "aggregate": dict(aggregate),
            "reward_semantics": {
                "training_reward_clipped": True,
                "evaluation_reward_clipped": False,
                "statistics": "population SD (ddof=0)",
            },
            "runtime": dict(evaluation.get("runtime_versions", {})),
            "command": self._portable_command(record),
            "limitations": [
                "fixed greedy-checkpoint-10-seed-v1 verification protocol",
                "descriptive evaluation of a registered checkpoint",
                "not a learning-quality or generalization claim",
            ],
            "artifact_ids": [artifact_id],
        }
        if self.registry.get_evaluation(evaluation_id) is None:
            self.registry.create_evaluation(evaluation_record)
        self._register_result_artifact(
            run_id=record.run_id,
            artifact_id=artifact_id,
            reference=reference,
            kind="json",
            role="evaluation",
            mime_type="application/json",
            checkpoint_id=target_checkpoint_id,
            evaluation_id=evaluation_id,
            model_id=str(model.get("model_id")) if model.get("model_id") else None,
        )
        return {
            "evaluation_id": evaluation_id,
            "checkpoint_id": target_checkpoint_id,
            "model_id": model.get("model_id"),
            "episodes": len(normalized),
        }

    def _ingest_smoke_train(
        self,
        record: RunRecord,
        run: Mapping[str, Any],
        result: Mapping[str, Any],
        artifacts: Mapping[str, Any],
    ) -> dict[str, Any]:
        training = result.get("training")
        checkpoint_ref = artifacts.get("checkpoint")
        metrics_ref = artifacts.get("metrics")
        training_ref = artifacts.get("training_result")
        if not all(
            isinstance(value, Mapping)
            for value in (training, checkpoint_ref, metrics_ref, training_ref)
        ):
            raise JobError("completed smoke training requires checkpoint and metrics evidence")
        assert isinstance(training, Mapping)
        assert isinstance(checkpoint_ref, Mapping)
        assert isinstance(metrics_ref, Mapping)
        assert isinstance(training_ref, Mapping)
        from .evidence import validate_metrics_jsonl

        _metrics_path, resolved_metrics = self._resolve_artifact_path(
            metrics_ref.get("path"), field="metrics.path"
        )
        metrics_summary = validate_metrics_jsonl(resolved_metrics)
        if metrics_summary["last_step"] != int(training["steps"]):
            raise JobError("metrics last step does not match training step")
        if metrics_summary["terminal_event_count"] != 1:
            raise JobError("training requires exactly one terminal metrics event")
        checkpoint_id = f"{record.run_id}-checkpoint"
        model_id = f"{record.run_id}-model"
        checkpoint_path, resolved_checkpoint = self._resolve_artifact_path(
            checkpoint_ref.get("path"), field="checkpoint.path"
        )
        checkpoint_sha = str(checkpoint_ref["sha256"])
        complete = training.get("status") == "complete"
        if self.registry.get_checkpoint(checkpoint_id) is None:
            self.registry.create_checkpoint(
                {
                    "checkpoint_id": checkpoint_id,
                    "run_id": record.run_id,
                    "status": "completed",
                    "step": int(training["steps"]),
                    "training_complete": complete,
                    "path": checkpoint_path,
                    "available": True,
                    "sha256": checkpoint_sha,
                    "bytes": resolved_checkpoint.stat().st_size,
                    "config_digest": str(run["config_digest"]),
                    "source_digest": str(run["source_digest"]),
                    "format": "torch",
                    "metadata": {
                        "trusted_local_artifact": True,
                        "replay_state_serialized": False,
                        "emulator_state_serialized": False,
                        "warm_restart": False,
                    },
                }
            )
        if self.registry.get_model(model_id) is None:
            self.registry.create_model(
                {
                    "model_id": model_id,
                    "run_id": record.run_id,
                    "checkpoint_id": checkpoint_id,
                    "status": "completed",
                    "name": "bounded smoke checkpoint",
                    "path": checkpoint_path,
                    "available": True,
                    "sha256": checkpoint_sha,
                    "config_digest": str(run["config_digest"]),
                    "source_digest": str(run["source_digest"]),
                    "metadata": {"training_complete": complete},
                }
            )
        for name, reference, kind, role, mime_type in (
            (
                "checkpoint",
                checkpoint_ref,
                "checkpoint",
                "model_checkpoint",
                "application/octet-stream",
            ),
            ("metrics", metrics_ref, "jsonl", "training_metrics", "application/x-ndjson"),
            ("training", training_ref, "json", "training_result", "application/json"),
        ):
            self._register_result_artifact(
                run_id=record.run_id,
                artifact_id=f"{record.run_id}-{name}-artifact",
                reference=reference,
                kind=kind,
                role=role,
                mime_type=mime_type,
                checkpoint_id=checkpoint_id if name == "checkpoint" else None,
                model_id=model_id if name == "checkpoint" else None,
            )
        return {
            "completed_steps": int(training["steps"]),
            "training_complete": complete,
            "metrics_last_step": int(metrics_summary["last_step"]),
        }

    def _ingest_completed(self, record: RunRecord, run: Mapping[str, Any]) -> dict[str, Any]:
        """Register a worker result before allowing the run to become complete."""

        if not record.result_path:
            raise JobError("completed worker state is missing result_path")
        result_file = self.root / record.result_path
        if not result_file.is_file():
            raise JobError("completed worker state is missing result.json")
        result = read_json(result_file)
        if result.get("status") != "complete":
            raise JobError("worker result is not complete")
        artifacts = result.get("artifacts")
        if not isinstance(artifacts, Mapping):
            raise JobError("completed profile requires hashed artifacts")
        if record.profile == "preflight":
            return self._ingest_preflight(record, result, artifacts)
        if record.profile == "random_evaluate":
            return self._ingest_random_evaluation(record, run, result, artifacts)
        if record.profile == "checkpoint_evaluate":
            return self._ingest_registered_evaluation(record, run, result, artifacts)
        if record.profile == "smoke_train":
            return self._ingest_smoke_train(record, run, result, artifacts)
        training = result.get("training")
        evaluation = result.get("evaluation")
        playback = result.get("playback")
        if not isinstance(training, Mapping) or not isinstance(evaluation, Mapping):
            raise JobError("completed pipeline requires training and evaluation records")
        if not isinstance(playback, Mapping):
            raise JobError("completed pipeline requires real checkpoint playback evidence")
        checkpoint_ref = artifacts.get("checkpoint")
        if not isinstance(checkpoint_ref, Mapping):
            raise JobError("completed pipeline requires a checkpoint artifact")
        checkpoint_path, resolved_checkpoint = self._resolve_artifact_path(
            checkpoint_ref.get("path"), field="checkpoint.path"
        )
        checkpoint_sha = str(checkpoint_ref.get("sha256", ""))
        if not checkpoint_sha:
            raise JobError("checkpoint artifact requires path and SHA-256")
        if evaluation.get("checkpoint_sha256") != checkpoint_sha:
            raise JobError("evaluation checkpoint SHA-256 does not match training artifact")
        if playback.get("checkpoint_sha256") != checkpoint_sha:
            raise JobError("playback checkpoint SHA-256 does not match training artifact")
        playback_frames = playback.get("frames")
        if not isinstance(playback_frames, list) or not playback_frames:
            raise JobError("completed pipeline requires registered rgb_array frames")
        metrics_ref = artifacts.get("metrics")
        if not isinstance(metrics_ref, Mapping) or not metrics_ref.get("path"):
            raise JobError("completed pipeline requires a metrics artifact")
        from .evidence import validate_metrics_jsonl

        _metrics_path, resolved_metrics = self._resolve_artifact_path(
            metrics_ref.get("path"), field="metrics.path"
        )
        metrics_summary = validate_metrics_jsonl(resolved_metrics)
        if metrics_summary["last_step"] != int(training["steps"]):
            raise JobError("metrics last step does not match training completion step")
        if metrics_summary["terminal_event_count"] != 1:
            raise JobError("completed training requires exactly one terminal metrics event")
        if not metrics_summary["continuous_claim_allowed"]:
            raise JobError("fresh smoke profile unexpectedly contains a resume boundary")

        run_id = record.run_id
        checkpoint_id = f"{run_id}-checkpoint"
        model_id = f"{run_id}-model"
        evaluation_id = f"{run_id}-evaluation"
        config_digest = str(run["config_digest"])
        source_digest = str(run["source_digest"])
        training_complete = training.get("status") == "complete"
        if self.registry.get_checkpoint(checkpoint_id) is None:
            self.registry.create_checkpoint(
                {
                    "checkpoint_id": checkpoint_id,
                    "run_id": run_id,
                    "status": "completed",
                    "step": int(training["steps"]),
                    "training_complete": training_complete,
                    "path": checkpoint_path,
                    "available": True,
                    "sha256": checkpoint_sha,
                    "bytes": resolved_checkpoint.stat().st_size,
                    "config_digest": config_digest,
                    "source_digest": source_digest,
                    "format": "torch",
                    "metadata": {
                        "state_components": [
                            "online_network",
                            "target_network",
                            "optimizer",
                            "rng_state",
                        ],
                        "replay_state_serialized": False,
                        "emulator_state_serialized": False,
                        "warm_restart": False,
                        "last_metrics_step": int(training["steps"]),
                        "verified_load_at": _utc_now(),
                        "trusted_local_artifact": True,
                    },
                }
            )
        if self.registry.get_model(model_id) is None:
            self.registry.create_model(
                {
                    "model_id": model_id,
                    "run_id": run_id,
                    "checkpoint_id": checkpoint_id,
                    "status": "completed",
                    "name": f"{record.profile} checkpoint",
                    "path": checkpoint_path,
                    "available": True,
                    "sha256": checkpoint_sha,
                    "config_digest": config_digest,
                    "source_digest": source_digest,
                    "metadata": {"not_a_learning_claim": True},
                }
            )

        episode_seeds, normalized_episodes, aggregate = self._evaluation_ledger(
            evaluation, label="pipeline"
        )
        base_seed = episode_seeds[0]
        evaluation_artifact_id = f"{run_id}-evaluation-artifact"
        if self.registry.get_evaluation(evaluation_id) is None:
            self.registry.create_evaluation(
                {
                    "evaluation_id": evaluation_id,
                    "run_id": run_id,
                    "checkpoint_id": checkpoint_id,
                    "status": "completed",
                    "policy": "checkpoint",
                    "env_id": str(evaluation.get("env_id", "ALE/Pong-v5")),
                    "config_digest": config_digest,
                    "source_digest": source_digest,
                    "seed": base_seed,
                    "episode_seeds": episode_seeds,
                    "episodes": normalized_episodes,
                    "episodes_requested": len(normalized_episodes),
                    "episodes_completed": len(normalized_episodes),
                    "epsilon": 0.0,
                    "device": str(evaluation.get("device", training.get("device", "cpu"))),
                    "aggregate": dict(aggregate),
                    "reward_semantics": {
                        "training_reward_clipped": True,
                        "evaluation_reward_clipped": False,
                        "statistics": "population SD (ddof=0)",
                    },
                    "runtime": dict(evaluation.get("runtime_versions", {})),
                    "command": self._portable_command(record),
                    "limitations": [
                        "verification-only smoke profile",
                        "one evaluation episode",
                        "not a learning-quality claim",
                    ],
                    "artifact_ids": [evaluation_artifact_id],
                }
            )

        artifact_specs = {
            "checkpoint": ("checkpoint", "model_checkpoint", "application/octet-stream"),
            "metrics": ("jsonl", "training_metrics", "application/x-ndjson"),
            "training_result": ("json", "training_result", "application/json"),
            "evaluation": ("json", "evaluation", "application/json"),
            "playback_manifest": ("json", "playback_manifest", "application/json"),
        }
        for name, (kind, role, mime_type) in artifact_specs.items():
            reference = artifacts.get(name)
            if not isinstance(reference, Mapping):
                raise JobError(f"completed pipeline is missing {name} artifact")
            artifact_id = (
                evaluation_artifact_id if name == "evaluation" else f"{run_id}-{name}-artifact"
            )
            if self.registry.get_artifact(artifact_id) is not None:
                continue
            path, resolved_path = self._resolve_artifact_path(
                reference.get("path"), field=f"{name}.path"
            )
            sha256 = str(reference.get("sha256", ""))
            linked_checkpoint = (
                checkpoint_id if name in {"checkpoint", "playback_manifest"} else None
            )
            linked_model = model_id if name in {"checkpoint", "playback_manifest"} else None
            linked_evaluation = evaluation_id if name == "evaluation" else None
            self.registry.create_artifact(
                {
                    "artifact_id": artifact_id,
                    "run_id": run_id,
                    "checkpoint_id": linked_checkpoint,
                    "evaluation_id": linked_evaluation,
                    "model_id": linked_model,
                    "status": "completed",
                    "kind": kind,
                    "role": role,
                    "path": path,
                    "available": True,
                    "sha256": sha256,
                    "bytes": resolved_path.stat().st_size,
                    "mime_type": mime_type,
                    "immutable": True,
                    "metadata": {"profile": record.profile},
                }
            )
        for index, frame in enumerate(playback_frames):
            if not isinstance(frame, Mapping):
                raise JobError("playback frame must be an object")
            frame_index = int(frame.get("index", index))
            if frame_index != index:
                raise JobError("playback frame indexes must be contiguous")
            path, resolved_path = self._resolve_artifact_path(
                frame.get("path"), field=f"playback.frames[{index}].path"
            )
            sha256 = str(frame.get("sha256", ""))
            if not sha256:
                raise JobError("playback frame requires a path and SHA-256")
            artifact_id = f"{run_id}-frame-{index:06d}"
            if self.registry.get_artifact(artifact_id) is not None:
                continue
            self.registry.create_artifact(
                {
                    "artifact_id": artifact_id,
                    "run_id": run_id,
                    "checkpoint_id": checkpoint_id,
                    "evaluation_id": evaluation_id,
                    "model_id": model_id,
                    "status": "completed",
                    "kind": "frame",
                    "role": "rgb_array_playback_frame",
                    "path": path,
                    "available": True,
                    "sha256": sha256,
                    "bytes": resolved_path.stat().st_size,
                    "mime_type": str(frame.get("mime", "image/png")),
                    "immutable": True,
                    "metadata": {
                        "index": index,
                        "width": frame.get("width"),
                        "height": frame.get("height"),
                        "action": frame.get("action"),
                        "reward": frame.get("reward"),
                        "terminated": frame.get("terminated"),
                        "truncated": frame.get("truncated"),
                    },
                }
            )
        return {
            "completed_steps": int(training["steps"]),
            "updates": int(training.get("updates", 0)),
            "episodes": int(training.get("episodes", 0)),
            "metrics_last_step": int(metrics_summary["last_step"]),
            "playback_frames": len(playback_frames),
        }

    @staticmethod
    def _json_digest(value: Mapping[str, Any]) -> str:
        import hashlib

        return hashlib.sha256(
            json.dumps(dict(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


ProcessFactory = Callable[..., subprocess.Popen[Any]]


class JobManager:
    """Start and supervise one local subprocess per named run."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        *,
        jobs_dir: str | Path | None = None,
        python_executable: str | Path | None = None,
        process_factory: ProcessFactory | None = None,
        registry: Any | None = None,
    ) -> None:
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.jobs_dir = Path(jobs_dir or self.project_root / "data" / "jobs").resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.python_executable = str(python_executable or sys.executable)
        self.process_factory = process_factory or subprocess.Popen
        self._processes: dict[str, subprocess.Popen[Any]] = {}
        self._registry = _RegistryAdapter(self.project_root, registry=registry)
        self._lock_path = self.jobs_dir / ".manager.lock"
        with self._manager_lock():
            self._reconcile_stale_unlocked()

    def close(self) -> None:
        """Release manager-owned local resources."""

        self._registry.close()

    def __enter__(self) -> JobManager:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - defensive interpreter cleanup.
        with suppress(Exception):
            self.close()

    @contextmanager
    def _manager_lock(self) -> Iterator[None]:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _run_dir(self, run_id: str) -> Path:
        validate_run_id(run_id)
        return self.jobs_dir / run_id

    def _state_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "state.json"

    def _load_record(self, run_id: str) -> RunRecord:
        state_path = self._state_path(run_id)
        record = RunRecord.from_dict(read_json(state_path))
        self._validate_record_location(record, state_path)
        return record

    def _validate_record_location(self, record: RunRecord, state_path: Path) -> None:
        if record.run_id != state_path.parent.name:
            raise JobError("job state run_id does not match its state directory")
        recorded_dir = (self.project_root / record.run_dir).resolve()
        if recorded_dir != state_path.parent.resolve():
            raise JobError("job state run_dir does not match its state directory")
        for field_name in ("result_path", "stdout_path", "stderr_path"):
            relative = getattr(record, field_name)
            if relative is None:
                continue
            candidate = (self.project_root / relative).resolve(strict=False)
            try:
                candidate.relative_to(recorded_dir)
            except ValueError as exc:
                raise JobError(
                    f"job state {field_name} resolves outside its run directory"
                ) from exc

    def _save_record(self, record: RunRecord) -> RunRecord:
        record.updated_at = _utc_now()
        # Registry first: lifecycle state must not appear locally committed when
        # the authoritative SQLite transition was rejected.
        self._registry.sync(record)
        atomic_write_json(self._state_path(record.run_id), record.to_dict())
        return record

    def _iter_records(self) -> list[RunRecord]:
        records: list[RunRecord] = []
        for state_path in sorted(self.jobs_dir.glob("*/state.json")):
            try:
                record = RunRecord.from_dict(read_json(state_path))
                self._validate_record_location(record, state_path)
                records.append(record)
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise JobError(f"invalid job state blocks execution: {state_path}") from exc
            except JobError as exc:
                raise JobError(f"invalid job state blocks execution: {state_path}: {exc}") from exc
        return records

    def _reconcile_stale_unlocked(self) -> list[RunRecord]:
        changed: list[RunRecord] = []
        for record in self._iter_records():
            if record.status in TERMINAL_STATUSES:
                reconciled = self._reconcile_terminal_unlocked(record)
                if reconciled is not None:
                    changed.append(reconciled)
                continue
            if record.status not in ACTIVE_STATUSES:
                continue
            if record.status == "running":
                process = self._processes.get(record.run_id)
                if process is not None and process.poll() is None:
                    continue
                if process is None and _pid_matches_worker(
                    record.pid, record.run_id, record.command
                ):
                    continue
            record.status = "interrupted"
            record.reason = (
                "worker process was absent or PID identity did not match during "
                "startup reconciliation"
            )
            record.return_code = None
            changed.append(self._save_record(record))
        return changed

    def _reconcile_terminal_unlocked(self, record: RunRecord) -> RunRecord | None:
        """Reconcile a worker-published terminal state after a manager restart.

        A worker publishes ``result.json`` and then atomically marks its local
        state terminal.  The manager may therefore be restarted in the small
        window before it has ingested that evidence into SQLite.  Terminal
        records are synced here, while unchanged records avoid a needless
        state-file rewrite on every list/startup call.
        """

        before = record.to_dict()
        process = self._processes.get(record.run_id)
        if process is not None:
            return_code = process.poll()
            if return_code is None:
                wait = getattr(process, "wait", None)
                if callable(wait):
                    try:
                        return_code = wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        return_code = None
                elif record.return_code is not None:
                    return_code = record.return_code
            if return_code is not None:
                self._processes.pop(record.run_id, None)
                if record.return_code is None:
                    record.return_code = int(return_code)
        self._refresh_result_artifacts(record)
        self._refresh_log_artifacts(record)
        try:
            self._registry.sync(record)
        except Exception as completion_error:
            if record.status != "complete":
                raise
            # Keep the local state and SQLite lifecycle truthful when
            # evidence validation or ingestion rejects a worker completion.
            # Registry.transaction() has already rolled back child evidence.
            record.status = "failed"
            record.reason = f"registry rejected terminal evidence: {str(completion_error)[:300]}"
            record.return_code = record.return_code or 1
            try:
                return self._save_record(record)
            except Exception as failure_error:
                raise failure_error from completion_error

        if record.to_dict() == before:
            return None
        record.updated_at = _utc_now()
        atomic_write_json(self._state_path(record.run_id), record.to_dict())
        return record

    def reconcile_stale(self) -> list[dict[str, Any]]:
        """Mark active records whose worker is gone as ``interrupted``."""

        with self._manager_lock():
            return [record.to_dict() for record in self._reconcile_stale_unlocked()]

    def _assert_no_active_unlocked(self) -> None:
        self._reconcile_stale_unlocked()
        active = [record for record in self._iter_records() if record.status in ACTIVE_STATUSES]
        if active:
            raise ActiveRunError(f"run {active[0].run_id!r} is already active")

    def start(
        self,
        profile: str,
        *,
        run_id: str | None = None,
        checkpoint_id: str | None = None,
    ) -> dict[str, Any]:
        """Start one allowlisted worker profile and return its state."""

        spec = _validate_profile(profile)
        request = _validated_request(profile, checkpoint_id)
        chosen_id = validate_run_id(run_id) if run_id is not None else _new_run_id()
        with self._manager_lock():
            self._assert_no_active_unlocked()
            run_dir = self._run_dir(chosen_id)
            if run_dir.exists():
                raise JobError(f"run directory already exists: {chosen_id}")
            run_dir.mkdir(parents=True)
            state_path = run_dir / "state.json"
            result_path = run_dir / "result.json"
            stdout_path = run_dir / "stdout.log"
            stderr_path = run_dir / "stderr.log"
            command = [
                self.python_executable,
                "-m",
                "arcade_rl.worker",
                "--profile",
                spec.name,
                "--run-id",
                chosen_id,
                "--project-root",
                str(self.project_root),
                "--run-dir",
                str(run_dir),
                "--state-file",
                str(state_path),
                "--result-file",
                str(result_path),
            ]
            if checkpoint_id is not None:
                command.extend(["--checkpoint-id", request["checkpoint_id"]])
            created_at = _utc_now()
            record = RunRecord(
                run_id=chosen_id,
                profile=spec.name,
                status="pending",
                run_dir=_relative_path(run_dir, self.project_root),
                created_at=created_at,
                updated_at=created_at,
                command=command,
                result_path=_relative_path(result_path, self.project_root),
                stdout_path=_relative_path(stdout_path, self.project_root),
                stderr_path=_relative_path(stderr_path, self.project_root),
                request=request,
            )
            self._save_record(record)
            child_env = os.environ.copy()
            child_env["PYTHONUNBUFFERED"] = "1"
            child_env["ARCADE_RL_LOCAL_ONLY"] = "1"
            child_env["ARCADE_RL_PROJECT_ROOT"] = str(self.project_root)
            source_dir = self.project_root / "src"
            existing_pythonpath = child_env.get("PYTHONPATH")
            child_env["PYTHONPATH"] = os.pathsep.join(
                part for part in (str(source_dir), existing_pythonpath) if part
            )
            try:
                with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
                    process = self.process_factory(
                        command,
                        cwd=str(self.project_root),
                        env=child_env,
                        stdout=stdout,
                        stderr=stderr,
                        shell=False,
                    )
            except Exception as exc:
                record.status = "failed"
                record.reason = f"could not start worker: {exc}"
                record.return_code = None
                self._save_record(record)
                raise JobError(record.reason) from exc
            record.status = "running"
            record.pid = int(process.pid)
            self._processes[chosen_id] = process
            self._save_record(record)
        return record.to_dict()

    create_run = start

    def _refresh_log_artifacts(self, record: RunRecord) -> RunRecord:
        for label, relative in (("stdout", record.stdout_path), ("stderr", record.stderr_path)):
            if not relative:
                continue
            path = self.project_root / relative
            if path.exists():
                record.artifacts[label] = {
                    "path": relative,
                    "sha256": _sha256(path),
                }
        return record

    def _refresh_result_artifacts(self, record: RunRecord) -> RunRecord:
        if not record.result_path:
            return record
        result_path = self.project_root / record.result_path
        if not result_path.is_file():
            return record
        try:
            payload = read_json(result_path)
        except (OSError, JobError, json.JSONDecodeError):
            return record
        artifacts = payload.get("artifacts", {})
        if isinstance(artifacts, Mapping):
            for name, value in artifacts.items():
                if isinstance(value, Mapping):
                    record.artifacts[str(name)] = {
                        "path": str(value["path"]) if value.get("path") else None,
                        "sha256": str(value["sha256"]) if value.get("sha256") else None,
                    }
        return record

    def _finalize_after_exit(self, record: RunRecord, return_code: int | None) -> RunRecord:
        record.return_code = return_code
        if record.status in ACTIVE_STATUSES:
            if return_code is not None and return_code < 0:
                record.status = "interrupted"
                record.reason = "worker exited from a signal"
            else:
                record.status = "failed"
                record.reason = "worker exited without a terminal state"
        self._refresh_log_artifacts(record)
        return self._save_record(record)

    def poll(self, run_id: str) -> dict[str, Any]:
        """Return current state and reconcile an exited worker."""

        validate_run_id(run_id)
        with self._manager_lock():
            record = self._load_record(run_id)
            if record.status in ACTIVE_STATUSES:
                process = self._processes.get(run_id)
                return_code = process.poll() if process is not None else None
                if process is None and not _pid_matches_worker(record.pid, run_id, record.command):
                    record.status = "interrupted"
                    record.reason = (
                        "worker process was absent or PID identity did not match during polling"
                    )
                    record.return_code = None
                    return self._save_record(record).to_dict()
                if process is not None and return_code is not None:
                    self._processes.pop(run_id, None)
                    return self._finalize_after_exit(record, int(return_code)).to_dict()
            elif record.status in TERMINAL_STATUSES:
                self._reconcile_terminal_unlocked(record)
            return record.to_dict()

    get_run = poll
    poll_run = poll

    def list_runs(self) -> list[dict[str, Any]]:
        with self._manager_lock():
            self._reconcile_stale_unlocked()
            records = sorted(self._iter_records(), key=lambda item: item.created_at)
            return [record.to_dict() for record in records]

    def cancel(
        self,
        run_id: str,
        *,
        term_timeout: float = 5.0,
        kill_timeout: float = 2.0,
    ) -> dict[str, Any]:
        """Terminate a worker with TERM, then bounded KILL if necessary."""

        validate_run_id(run_id)
        if term_timeout < 0 or kill_timeout < 0:
            raise ValueError("cancel timeouts must be non-negative")
        with self._manager_lock():
            record = self._load_record(run_id)
            if record.status not in ACTIVE_STATUSES:
                return record.to_dict()
            process = self._processes.get(run_id)
            if process is None and not _pid_matches_worker(record.pid, run_id, record.command):
                record.status = "interrupted"
                record.reason = (
                    "cancel refused to signal a process whose PID identity did not match "
                    "the registered worker"
                )
                record.return_code = None
                self._refresh_log_artifacts(record)
                return self._save_record(record).to_dict()
            try:
                if process is not None:
                    process.terminate()
                elif record.pid is not None and _pid_matches_worker(
                    record.pid, run_id, record.command
                ):
                    os.kill(record.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self._wait_for_exit(process, record.pid, term_timeout)
            if process is not None:
                still_running = process.poll() is None
            else:
                still_running = _pid_matches_worker(record.pid, run_id, record.command)
            if still_running:
                try:
                    if process is not None:
                        process.kill()
                    elif record.pid is not None and _pid_matches_worker(
                        record.pid, run_id, record.command
                    ):
                        os.kill(record.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self._wait_for_exit(process, record.pid, kill_timeout)
                if process is not None:
                    still_running = process.poll() is None
                else:
                    still_running = _pid_matches_worker(record.pid, run_id, record.command)
                if still_running:
                    record.reason = (
                        "cancellation timed out after SIGKILL; registered worker is still alive"
                    )
                    record.return_code = None
                    self._refresh_log_artifacts(record)
                    self._save_record(record)
                    raise JobError(record.reason)
            record.status = "interrupted"
            record.reason = "cancelled by caller"
            if process is not None:
                record.return_code = process.poll()
            self._refresh_log_artifacts(record)
            return self._save_record(record).to_dict()

    cancel_run = cancel

    @staticmethod
    def _wait_for_exit(
        process: subprocess.Popen[Any] | None,
        pid: int | None,
        timeout: float,
    ) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process is not None:
                if process.poll() is not None:
                    return
            elif not _pid_alive(pid):
                return
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


__all__ = [
    "ALLOWED_PROFILES",
    "ACTIVE_STATUSES",
    "TRAINING_PIPELINE_PROFILES",
    "TERMINAL_STATUSES",
    "ActiveRunError",
    "InvalidCheckpointIdError",
    "InvalidRunIdError",
    "JobError",
    "JobManager",
    "ProfileSpec",
    "RunRecord",
    "UnknownProfileError",
    "atomic_write_json",
    "read_json",
    "validate_checkpoint_id",
    "validate_run_id",
]
