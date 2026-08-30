"""Local SQLite registry for reproducible reinforcement-learning evidence.

The registry is deliberately small and file-backed.  It is intended for one
local worker at a time; jobs and web layers can share the JSON-safe dictionaries
returned by this module without depending on SQLite row objects.
"""

# The schema is embedded here so a fresh local registry is self-contained.
# Long SQL lines are intentionally kept readable as statements.
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from statistics import fmean, pstdev
from typing import Any, Self

from .protocols import CHECKPOINT_EVALUATION_PROTOCOL, CHECKPOINT_EVALUATION_SEEDS

CURRENT_SCHEMA_VERSION = 1
DEFAULT_REGISTRY_PATH = Path("data/arcade_rl.sqlite3")
ID_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{2,127})$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

STATUSES = frozenset({"planned", "running", "completed", "failed", "interrupted", "imported"})
TERMINAL_STATUSES = frozenset({"completed", "failed", "interrupted", "imported"})
RUN_TRANSITIONS: dict[str, frozenset[str]] = {
    "planned": frozenset({"running", "failed", "interrupted", "imported"}),
    "running": frozenset({"completed", "failed", "interrupted"}),
    "completed": frozenset(),
    "failed": frozenset(),
    "interrupted": frozenset(),
    "imported": frozenset(),
}
PIPELINE_PROFILES = frozenset({"smoke_pipeline", "pixel_catch_pipeline"})

RUN_FIELDS = frozenset(
    {
        "run_id",
        "algorithm",
        "env_id",
        "status",
        "seed",
        "device",
        "spec",
        "config_digest",
        "source_digest",
        "runtime_digest",
        "runtime",
        "command",
        "started_at",
        "finished_at",
        "parent_run_id",
        "warm_restart",
        "continuous_claim_allowed",
        "claim",
        "limitations",
        "notes",
    }
)
CHECKPOINT_FIELDS = frozenset(
    {
        "checkpoint_id",
        "run_id",
        "status",
        "step",
        "training_complete",
        "path",
        "available",
        "sha256",
        "bytes",
        "config_digest",
        "source_digest",
        "format",
        "parent_checkpoint_id",
        "metadata",
        "created_at",
    }
)
EVALUATION_FIELDS = frozenset(
    {
        "evaluation_id",
        "run_id",
        "checkpoint_id",
        "status",
        "policy",
        "env_id",
        "config_digest",
        "source_digest",
        "seed",
        "episode_seeds",
        "episodes",
        "episodes_requested",
        "episodes_completed",
        "epsilon",
        "device",
        "aggregate",
        "reward_semantics",
        "runtime",
        "command",
        "limitations",
        "artifact_ids",
        "created_at",
    }
)
ARTIFACT_FIELDS = frozenset(
    {
        "artifact_id",
        "run_id",
        "checkpoint_id",
        "evaluation_id",
        "model_id",
        "status",
        "kind",
        "role",
        "path",
        "available",
        "sha256",
        "bytes",
        "mime_type",
        "immutable",
        "metadata",
        "created_at",
    }
)
MODEL_FIELDS = frozenset(
    {
        "model_id",
        "run_id",
        "checkpoint_id",
        "status",
        "name",
        "path",
        "available",
        "sha256",
        "config_digest",
        "source_digest",
        "metadata",
        "created_at",
    }
)

EPISODE_FIELDS = frozenset({"episode", "seed", "reward", "length", "terminated", "truncated"})
AGGREGATE_FIELDS = frozenset(
    {
        "episodes",
        "mean_reward",
        "std_reward",
        "std_reward_population",
        "population_std_reward",
        "min_reward",
        "max_reward",
        "mean_length",
        "std_length",
        "std_length_population",
        "total_reward",
        "terminated_count",
        "truncated_count",
        "terminated_rate",
        "truncated_rate",
    }
)


class RegistryError(ValueError):
    """Raised when a registry operation would violate its evidence contract."""


class UnknownFieldError(RegistryError):
    """Raised when a public record contains a field outside its schema."""


class InvalidTransitionError(RegistryError):
    """Raised when an entity status transition is not allowed."""


def utc_now() -> str:
    """Return a stable, JSON-safe UTC timestamp."""

    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_id(value: str, *, field: str = "id") -> str:
    """Validate a stable public identifier and reject path-like values."""

    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise RegistryError(
            f"{field} must be 3-128 lowercase characters using only a-z, 0-9, '.', '_' or '-'"
        )
    if value in {".", ".."} or "/" in value or "\\" in value:
        raise RegistryError(f"{field} must not be a path")
    return value


def validate_sha256(value: str, *, field: str = "sha256") -> str:
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise RegistryError(f"{field} must be exactly 64 lowercase hexadecimal characters")
    return value


def _json_value(value: Any, *, field: str) -> Any:
    """Round-trip a value through strict JSON to guarantee API-safe output."""

    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
        return json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"{field} must be JSON-safe") from exc


def json_text(value: Any, *, field: str) -> str:
    _json_value(value, field=field)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_digest(value: Any) -> str:
    """Return a deterministic SHA-256 digest for a JSON-safe value."""

    return hashlib.sha256(json_text(value, field="digest").encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading the whole file into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_path(value: str | Path, *, field: str = "path") -> str:
    """Normalize a relative POSIX path and reject traversal or absolute paths."""

    raw = str(value)
    if not raw or "\x00" in raw or "\\" in raw:
        raise RegistryError(f"{field} must be a non-empty relative POSIX path")
    if Path(raw).is_absolute() or raw.startswith("/"):
        raise RegistryError(f"{field} must be relative")
    parts = PurePosixPath(raw).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise RegistryError(f"{field} must not contain traversal components")
    return "/".join(parts)


def _resolve_under(root: Path, relative: str, *, field: str = "path") -> Path:
    safe = safe_relative_path(relative, field=field)
    root_resolved = root.resolve()
    candidate = (root_resolved / safe).resolve(strict=False)
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise RegistryError(f"{field} resolves outside the project root") from exc
    return candidate


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RegistryError(f"{field} must be an object")
    return value


def _require_fields(record: Mapping[str, Any], allowed: frozenset[str], *, entity: str) -> None:
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise UnknownFieldError(f"unknown {entity} field(s): {', '.join(unknown)}")


def _require_string(value: Any, *, field: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise RegistryError(f"{field} must be a non-empty string")
    return value


def _require_int(value: Any, *, field: str, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RegistryError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise RegistryError(f"{field} must be >= {minimum}")
    return value


def _require_bool(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise RegistryError(f"{field} must be boolean")
    return value


def _require_finite_number(value: Any, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise RegistryError(f"{field} must be a finite number")
    return float(value)


def _optional_sha(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    return validate_sha256(value, field=field)


def _optional_path(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    return safe_relative_path(value, field=field)


def _db_json(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise RegistryError("registry contains invalid JSON") from exc


def _row_to_json(row: sqlite3.Row) -> dict[str, Any]:
    result: dict[str, Any] = {}
    json_fields = {
        "spec_json": "spec",
        "runtime_json": "runtime",
        "claim_json": "claim",
        "limitations_json": "limitations",
        "notes_json": "notes",
        "metadata_json": "metadata",
        "episode_seeds_json": "episode_seeds",
        "episodes_json": "episodes",
        "aggregate_json": "aggregate",
        "reward_semantics_json": "reward_semantics",
        "artifact_ids_json": "artifact_ids",
    }
    for key in row.keys():  # noqa: SIM118 - sqlite3.Row exposes named columns
        value = row[key]
        if key in json_fields:
            result[json_fields[key]] = _db_json(value)
        elif key.endswith("_bool"):
            result[key.removesuffix("_bool")] = bool(value)
        else:
            result[key] = value
    return result


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    schema_key TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('planned','running','completed','failed','interrupted','imported')),
    algorithm TEXT NOT NULL,
    env_id TEXT NOT NULL,
    seed INTEGER NOT NULL,
    device TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    config_digest TEXT,
    source_digest TEXT,
    runtime_digest TEXT,
    runtime_json TEXT NOT NULL,
    command TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    parent_run_id TEXT REFERENCES runs(run_id),
    warm_restart_bool INTEGER NOT NULL DEFAULT 0 CHECK (warm_restart_bool IN (0,1)),
    continuous_claim_allowed_bool INTEGER NOT NULL DEFAULT 1 CHECK (continuous_claim_allowed_bool IN (0,1)),
    claim_json TEXT NOT NULL DEFAULT '{}',
    limitations_json TEXT NOT NULL DEFAULT '[]',
    notes_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    schema_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('planned','running','completed','failed','interrupted','imported')),
    step INTEGER NOT NULL CHECK (step >= 0),
    training_complete_bool INTEGER NOT NULL CHECK (training_complete_bool IN (0,1)),
    path TEXT,
    available_bool INTEGER NOT NULL DEFAULT 1 CHECK (available_bool IN (0,1)),
    sha256 TEXT NOT NULL,
    bytes INTEGER,
    config_digest TEXT,
    source_digest TEXT,
    format TEXT NOT NULL,
    parent_checkpoint_id TEXT REFERENCES checkpoints(checkpoint_id),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (run_id, sha256)
);
CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    checkpoint_id TEXT REFERENCES checkpoints(checkpoint_id),
    schema_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('planned','running','completed','failed','interrupted','imported')),
    policy TEXT NOT NULL,
    env_id TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    source_digest TEXT,
    seed INTEGER NOT NULL,
    episode_seeds_json TEXT NOT NULL,
    episodes_json TEXT NOT NULL,
    episodes_requested INTEGER NOT NULL CHECK (episodes_requested >= 1),
    episodes_completed INTEGER NOT NULL CHECK (episodes_completed >= 0),
    epsilon REAL NOT NULL,
    device TEXT NOT NULL,
    aggregate_json TEXT NOT NULL,
    reward_semantics_json TEXT NOT NULL,
    runtime_json TEXT NOT NULL,
    command TEXT,
    limitations_json TEXT NOT NULL DEFAULT '[]',
    artifact_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    checkpoint_id TEXT REFERENCES checkpoints(checkpoint_id),
    schema_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('planned','running','completed','failed','interrupted','imported')),
    name TEXT NOT NULL,
    path TEXT,
    available_bool INTEGER NOT NULL DEFAULT 1 CHECK (available_bool IN (0,1)),
    sha256 TEXT,
    config_digest TEXT,
    source_digest TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    checkpoint_id TEXT REFERENCES checkpoints(checkpoint_id),
    evaluation_id TEXT REFERENCES evaluations(evaluation_id),
    model_id TEXT REFERENCES models(model_id),
    schema_version INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('planned','running','completed','failed','interrupted','imported')),
    kind TEXT NOT NULL,
    role TEXT NOT NULL,
    path TEXT NOT NULL,
    available_bool INTEGER NOT NULL DEFAULT 1 CHECK (available_bool IN (0,1)),
    sha256 TEXT NOT NULL,
    bytes INTEGER,
    mime_type TEXT NOT NULL,
    immutable_bool INTEGER NOT NULL DEFAULT 1 CHECK (immutable_bool IN (0,1)),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (path, sha256)
);
CREATE TABLE IF NOT EXISTS state_transitions (
    transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    reason TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_checkpoints_run ON checkpoints(run_id, step);
CREATE INDEX IF NOT EXISTS idx_evaluations_run ON evaluations(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id, created_at);
"""


class Registry:
    """Transactional registry backed by one local SQLite database."""

    def __init__(
        self, path: str | Path = DEFAULT_REGISTRY_PATH, *, project_root: str | Path | None = None
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if project_root is not None:
            self.project_root = Path(project_root).resolve()
        else:
            resolved_path = self.path.resolve()
            self.project_root = (
                resolved_path.parent.parent
                if resolved_path.parent.name == "data"
                else resolved_path.parent
            )
        self.connection = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self._configure()
        self._migrate()

    def _configure(self) -> None:
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA busy_timeout = 5000")
        journal_mode = self.connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        if str(journal_mode).lower() != "wal":
            raise RegistryError(f"SQLite WAL mode unavailable: {journal_mode}")
        self.connection.execute("PRAGMA synchronous = NORMAL")

    def _migrate(self) -> None:
        current = int(self.connection.execute("PRAGMA user_version").fetchone()[0])
        if current > CURRENT_SCHEMA_VERSION:
            raise RegistryError(
                f"registry schema {current} is newer than supported {CURRENT_SCHEMA_VERSION}"
            )
        if current == CURRENT_SCHEMA_VERSION:
            return
        # sqlite3.executescript() commits any open transaction before running
        # DDL, so schema creation must happen before the metadata transaction.
        self.connection.executescript(SCHEMA_SQL)
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            now = utc_now()
            self.connection.execute(
                "INSERT INTO schema_meta(schema_key, schema_version, updated_at) VALUES ('registry', ?, ?) "
                "ON CONFLICT(schema_key) DO UPDATE SET schema_version=excluded.schema_version, updated_at=excluded.updated_at",
                (CURRENT_SCHEMA_VERSION, now),
            )
            self.connection.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
            self.connection.execute("COMMIT")
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """Run a write transaction with rollback on any validation/database error."""

        if self.connection.in_transaction:
            yield
            return
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.connection.execute("ROLLBACK")
            raise
        else:
            self.connection.execute("COMMIT")

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        self.close()

    def _record_transition(
        self,
        entity_type: str,
        entity_id: str,
        from_status: str | None,
        to_status: str,
        *,
        reason: str | None,
        metadata: Any,
    ) -> None:
        self.connection.execute(
            "INSERT INTO state_transitions(entity_type, entity_id, from_status, to_status, reason, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                entity_type,
                entity_id,
                from_status,
                to_status,
                reason,
                json_text(metadata or {}, field="transition.metadata"),
                utc_now(),
            ),
        )

    def _assert_training_pipeline_evidence(
        self,
        run: Mapping[str, Any],
        checkpoint: Mapping[str, Any],
    ) -> None:
        """Reconcile every artifact needed for a playable training pipeline.

        A subprocess result is not completion evidence by itself.  This gate
        resolves the graph represented in SQLite, re-hashes every available
        file, and then reconciles the registered playback manifest with its
        frame records.  Keeping this check at the registry boundary means a
        caller cannot mark a run complete by supplying only a hand-written
        summary or a partial set of artifact rows.
        """

        run_id = str(run["run_id"])
        checkpoint_id = str(checkpoint["checkpoint_id"])
        if checkpoint.get("status") != "completed":
            raise RegistryError("training pipeline checkpoint must be completed")
        if checkpoint.get("training_complete") is not True:
            raise RegistryError("training pipeline requires a training-complete checkpoint")
        if checkpoint.get("available") is not True:
            raise RegistryError("training pipeline checkpoint must be available")
        if checkpoint.get("run_id") != run_id:
            raise RegistryError("training pipeline checkpoint must belong to the run")
        if checkpoint.get("config_digest") != run.get("config_digest"):
            raise RegistryError("training pipeline checkpoint config digest does not match run")
        if checkpoint.get("source_digest") != run.get("source_digest"):
            raise RegistryError("training pipeline checkpoint source digest does not match run")
        checkpoint_path = checkpoint.get("path")
        checkpoint_sha = checkpoint.get("sha256")
        checkpoint_bytes = checkpoint.get("bytes")
        if not isinstance(checkpoint_path, str) or not isinstance(checkpoint_sha, str):
            raise RegistryError("training pipeline checkpoint requires available path and SHA-256")
        if not isinstance(checkpoint_bytes, int) or isinstance(checkpoint_bytes, bool):
            raise RegistryError("training pipeline checkpoint requires a byte count")
        self._verify_available_file(
            path=checkpoint_path,
            expected_sha256=validate_sha256(checkpoint_sha, field="checkpoint.sha256"),
            expected_bytes=checkpoint_bytes,
            entity="checkpoint",
        )

        evaluations = [
            item
            for item in self.list_evaluations(run_id)
            if item.get("status") == "completed"
            and item.get("policy") == "checkpoint"
            and item.get("checkpoint_id") == checkpoint_id
        ]
        if len(evaluations) != 1:
            raise RegistryError(
                "training pipeline requires exactly one completed checkpoint-policy evaluation"
            )
        evaluation = evaluations[0]
        evaluation_id = str(evaluation["evaluation_id"])
        evaluation_artifact_ids = evaluation.get("artifact_ids")
        if not isinstance(evaluation_artifact_ids, list) or not evaluation_artifact_ids:
            raise RegistryError("training pipeline evaluation requires artifact_ids")
        if any(not isinstance(artifact_id, str) for artifact_id in evaluation_artifact_ids):
            raise RegistryError("training pipeline evaluation artifact_ids must be strings")
        if len(set(evaluation_artifact_ids)) != len(evaluation_artifact_ids):
            raise RegistryError("training pipeline evaluation artifact_ids must be unique")

        artifacts = self.list_artifacts(run_id)

        def verified_artifact(
            artifact_id: Any,
            *,
            entity: str,
            require_immutable: bool = True,
        ) -> dict[str, Any]:
            if not isinstance(artifact_id, str):
                raise RegistryError(f"{entity} artifact ID must be a string")
            artifact = self.get_artifact(artifact_id)
            if artifact is None:
                raise RegistryError(f"missing {entity} artifact: {artifact_id}")
            if artifact.get("run_id") != run_id:
                raise RegistryError(f"{entity} artifact must belong to the same run")
            if artifact.get("status") != "completed":
                raise RegistryError(f"{entity} artifact must be completed")
            if artifact.get("available") is not True:
                raise RegistryError(f"{entity} artifact must be available")
            if require_immutable and artifact.get("immutable") is not True:
                raise RegistryError(f"{entity} artifact must be immutable")
            path = artifact.get("path")
            sha256 = artifact.get("sha256")
            byte_count = artifact.get("bytes")
            if not isinstance(path, str) or not isinstance(sha256, str):
                raise RegistryError(f"{entity} artifact requires path and SHA-256")
            if not isinstance(byte_count, int) or isinstance(byte_count, bool):
                raise RegistryError(f"{entity} artifact requires a byte count")
            self._verify_available_file(
                path=path,
                expected_sha256=validate_sha256(sha256, field=f"{entity}.sha256"),
                expected_bytes=byte_count,
                entity=entity,
            )
            return artifact

        metrics_artifacts = [
            item
            for item in artifacts
            if item.get("kind") == "jsonl" and item.get("role") == "training_metrics"
        ]
        if len(metrics_artifacts) != 1:
            raise RegistryError("training pipeline requires exactly one training metrics artifact")
        verified_artifact(metrics_artifacts[0]["artifact_id"], entity="training metrics")

        for artifact_id in evaluation_artifact_ids:
            artifact = verified_artifact(artifact_id, entity="evaluation")
            if artifact.get("evaluation_id") != evaluation_id:
                raise RegistryError("evaluation artifact must link to the same evaluation")
            if (
                artifact.get("kind") != "json"
                or artifact.get("role") != "evaluation"
                or artifact.get("mime_type") != "application/json"
            ):
                raise RegistryError("evaluation artifact must be registered evaluation JSON")

        models = [
            item
            for item in self.list_models(run_id)
            if item.get("status") == "completed"
            and item.get("available") is True
            and item.get("checkpoint_id") == checkpoint_id
        ]
        if len(models) != 1:
            raise RegistryError(
                "training pipeline requires exactly one completed available model for the checkpoint"
            )
        model = models[0]
        model_id = str(model["model_id"])
        model_path = model.get("path")
        if model_path != checkpoint_path:
            raise RegistryError("model path does not match the registered checkpoint")
        if model.get("sha256") != checkpoint_sha:
            raise RegistryError("model SHA-256 does not match the registered checkpoint")
        if model.get("config_digest") != checkpoint.get("config_digest"):
            raise RegistryError("model config digest does not match the checkpoint")
        if model.get("source_digest") != checkpoint.get("source_digest"):
            raise RegistryError("model source digest does not match the checkpoint")
        self._verify_available_file(
            path=model_path,
            expected_sha256=validate_sha256(model["sha256"], field="model.sha256"),
            expected_bytes=checkpoint_bytes,
            entity="model",
        )

        manifest_candidates = [
            item
            for item in artifacts
            if item.get("kind") == "json"
            and item.get("role") == "playback_manifest"
            and item.get("checkpoint_id") == checkpoint_id
            and item.get("model_id") == model_id
        ]
        if len(manifest_candidates) != 1:
            raise RegistryError(
                "training pipeline requires exactly one immutable playback manifest artifact"
            )
        manifest_artifact = manifest_candidates[0]
        if manifest_artifact.get("mime_type") != "application/json":
            raise RegistryError("playback manifest artifact must be application/json")
        verified_artifact(manifest_artifact["artifact_id"], entity="playback manifest")
        manifest_path, _ = self._verify_available_file(
            path=str(manifest_artifact["path"]),
            expected_sha256=validate_sha256(
                manifest_artifact["sha256"], field="playback_manifest.sha256"
            ),
            expected_bytes=manifest_artifact["bytes"],
            entity="playback manifest",
        )
        try:
            manifest_value = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RegistryError("playback manifest is not valid JSON") from exc
        if not isinstance(manifest_value, Mapping):
            raise RegistryError("playback manifest must be a JSON object")
        manifest_checkpoint_sha = manifest_value.get("checkpoint_sha256")
        if manifest_checkpoint_sha != checkpoint_sha:
            raise RegistryError("playback manifest checkpoint SHA-256 does not match checkpoint")
        if manifest_value.get("checkpoint_step") != checkpoint.get("step"):
            raise RegistryError("playback manifest checkpoint step does not match checkpoint")
        if manifest_value.get("checkpoint_training_complete") is not True:
            raise RegistryError("playback manifest checkpoint must be training-complete")
        if manifest_value.get("checkpoint_status") != "complete":
            raise RegistryError("playback manifest checkpoint status is not complete")
        if (
            manifest_value.get("policy") != "greedy_checkpoint"
            or manifest_value.get("epsilon") != 0.0
            or manifest_value.get("render_mode") != "rgb_array"
        ):
            raise RegistryError("playback manifest must describe greedy rgb_array inference")
        if manifest_value.get("checkpoint_bytes") != checkpoint_bytes:
            raise RegistryError("playback manifest checkpoint bytes do not match checkpoint")
        config_value = manifest_value.get("config")
        config_digest = manifest_value.get("config_sha256")
        if not isinstance(config_value, Mapping) or not isinstance(config_digest, str):
            raise RegistryError("playback manifest requires config and config SHA-256")
        if config_digest != run.get("config_digest"):
            raise RegistryError("playback manifest config digest does not match run")
        if json_digest(config_value) != config_digest:
            raise RegistryError("playback manifest config does not match its digest")

        frame_count = manifest_value.get("frame_count")
        frame_entries = manifest_value.get("frames")
        if (
            not isinstance(frame_count, int)
            or isinstance(frame_count, bool)
            or frame_count < 1
            or not isinstance(frame_entries, list)
            or len(frame_entries) != frame_count
        ):
            raise RegistryError("playback manifest frame count does not reconcile")
        if manifest_value.get("steps") is not None and manifest_value.get("steps") != frame_count:
            raise RegistryError("playback manifest steps do not reconcile with frame count")

        frame_artifacts = [item for item in artifacts if item.get("kind") == "frame"]
        if len(frame_artifacts) != frame_count:
            raise RegistryError("registered playback frame count does not match manifest")
        by_path: dict[str, dict[str, Any]] = {}
        for artifact in frame_artifacts:
            if artifact.get("checkpoint_id") != checkpoint_id:
                raise RegistryError("playback frame must link to the same checkpoint")
            if artifact.get("model_id") != model_id:
                raise RegistryError("playback frame must link to the same model")
            if artifact.get("evaluation_id") != evaluation_id:
                raise RegistryError("playback frame must link to the same evaluation")
            if artifact.get("role") != "rgb_array_playback_frame" or artifact.get(
                "mime_type"
            ) not in {"image/png", "image/jpeg", "image/webp", "image/x-portable-pixmap"}:
                raise RegistryError("playback frame must be a supported rgb_array image artifact")
            verified = verified_artifact(artifact["artifact_id"], entity="playback frame")
            frame_path = verified.get("path")
            if not isinstance(frame_path, str) or frame_path in by_path:
                raise RegistryError("registered playback frame paths must be unique")
            by_path[frame_path] = verified

        manifest_parent_value = Path(str(manifest_artifact["path"])).parent.as_posix()
        manifest_parent = (
            ""
            if manifest_parent_value == "."
            else safe_relative_path(manifest_parent_value, field="playback_manifest.path")
        )
        seen_indexes: set[int] = set()
        for expected_index, entry in enumerate(frame_entries):
            if not isinstance(entry, Mapping):
                raise RegistryError("playback manifest frame must be an object")
            index = entry.get("index")
            if not isinstance(index, int) or isinstance(index, bool) or index != expected_index:
                raise RegistryError("playback manifest frame indexes must be contiguous")
            if index in seen_indexes:
                raise RegistryError("playback manifest frame indexes must be unique")
            seen_indexes.add(index)
            raw_path = entry.get("path")
            if not isinstance(raw_path, str):
                raise RegistryError("playback manifest frame requires a path")
            relative_path = safe_relative_path(raw_path, field="playback.frame.path")
            candidate_paths = {relative_path}
            if manifest_parent:
                candidate_paths.add(safe_relative_path(f"{manifest_parent}/{relative_path}"))
            matching = [by_path[path] for path in candidate_paths if path in by_path]
            if len(matching) != 1:
                raise RegistryError(
                    "playback manifest frame path does not match a registered frame"
                )
            artifact = matching[0]
            if entry.get("sha256") != artifact.get("sha256"):
                raise RegistryError("playback manifest frame SHA-256 does not match registry")
            if entry.get("bytes") != artifact.get("bytes"):
                raise RegistryError("playback manifest frame byte count does not match registry")
            if entry.get("mime") != artifact.get("mime_type"):
                raise RegistryError("playback manifest frame MIME does not match registry")
            metadata = artifact.get("metadata")
            if (
                isinstance(metadata, Mapping)
                and metadata.get("index") is not None
                and metadata.get("index") != index
            ):
                raise RegistryError("registered playback frame index does not match manifest")

    def _assert_checkpoint_evaluation_evidence(self, run: Mapping[str, Any]) -> None:
        """Reconcile a cross-run registered checkpoint evaluation end to end."""

        run_id = str(run["run_id"])
        spec = run.get("spec") if isinstance(run.get("spec"), Mapping) else {}
        checkpoint_id = spec.get("target_checkpoint_id")
        target_run_id = spec.get("target_run_id")
        protocol = spec.get("protocol")
        expected_seeds = spec.get("episode_seeds")
        if (
            not isinstance(checkpoint_id, str)
            or not isinstance(target_run_id, str)
            or protocol != CHECKPOINT_EVALUATION_PROTOCOL
            or expected_seeds != list(CHECKPOINT_EVALUATION_SEEDS)
        ):
            raise RegistryError("checkpoint_evaluate run has an invalid fixed protocol target")

        checkpoint = self.get_checkpoint(checkpoint_id)
        if checkpoint is None or checkpoint.get("run_id") != target_run_id:
            raise RegistryError("checkpoint_evaluate target does not resolve to its source run")
        if checkpoint.get("status") not in {"completed", "imported"}:
            raise RegistryError("checkpoint_evaluate requires a completed or imported checkpoint")
        if checkpoint.get("available") is not True:
            raise RegistryError("checkpoint_evaluate requires available checkpoint bytes")
        if checkpoint.get("config_digest") != run.get("config_digest"):
            raise RegistryError("checkpoint_evaluate config digest does not match checkpoint")
        target_run = self.get_run(target_run_id)
        if not isinstance(target_run, Mapping):
            raise RegistryError("checkpoint_evaluate target run is missing")
        if run.get("env_id") != target_run.get("env_id"):
            raise RegistryError("checkpoint_evaluate environment does not match target run")
        target_spec = target_run.get("spec") if isinstance(target_run.get("spec"), Mapping) else {}
        run_environment = spec.get("environment")
        target_environment = target_spec.get("environment")
        if (
            not isinstance(run_environment, Mapping)
            or not isinstance(target_environment, Mapping)
            or dict(run_environment) != dict(target_environment)
        ):
            raise RegistryError(
                "checkpoint_evaluate environment specification does not match target run"
            )
        checkpoint_path = checkpoint.get("path")
        checkpoint_sha = checkpoint.get("sha256")
        checkpoint_bytes = checkpoint.get("bytes")
        if not isinstance(checkpoint_path, str) or not isinstance(checkpoint_sha, str):
            raise RegistryError("checkpoint_evaluate target requires path and SHA-256")
        self._verify_available_file(
            path=checkpoint_path,
            expected_sha256=validate_sha256(checkpoint_sha, field="checkpoint.sha256"),
            expected_bytes=checkpoint_bytes,
            entity="checkpoint_evaluate checkpoint",
        )

        models = [
            item
            for item in self.list_models(target_run_id)
            if item.get("checkpoint_id") == checkpoint_id
            and item.get("status") in {"completed", "imported"}
            and item.get("available") is True
        ]
        if len(models) != 1 or models[0].get("sha256") != checkpoint_sha:
            raise RegistryError(
                "checkpoint_evaluate requires one available model matching the checkpoint"
            )

        evaluations = [
            item
            for item in self.list_evaluations(run_id=run_id, checkpoint_id=checkpoint_id)
            if item.get("status") == "completed" and item.get("policy") == "checkpoint"
        ]
        if len(evaluations) != 1:
            raise RegistryError(
                "checkpoint_evaluate requires exactly one completed checkpoint evaluation"
            )
        evaluation = evaluations[0]
        evaluation_id = str(evaluation["evaluation_id"])
        if (
            evaluation.get("epsilon") != 0.0
            or evaluation.get("episode_seeds") != expected_seeds
            or evaluation.get("episodes_requested") != len(expected_seeds)
            or evaluation.get("episodes_completed") != len(expected_seeds)
            or evaluation.get("config_digest") != run.get("config_digest")
            or evaluation.get("source_digest") != run.get("source_digest")
            or evaluation.get("device") != "cpu"
        ):
            raise RegistryError("checkpoint_evaluate record does not match its run protocol")

        artifact_ids = evaluation.get("artifact_ids")
        if not isinstance(artifact_ids, list) or len(artifact_ids) != 1:
            raise RegistryError("checkpoint_evaluate requires one evaluation JSON artifact")
        artifact = self.get_artifact(str(artifact_ids[0]))
        if (
            artifact is None
            or artifact.get("run_id") != run_id
            or artifact.get("evaluation_id") != evaluation_id
            or artifact.get("checkpoint_id") != checkpoint_id
            or artifact.get("model_id") != models[0].get("model_id")
            or artifact.get("status") != "completed"
            or artifact.get("available") is not True
            or artifact.get("immutable") is not True
            or artifact.get("kind") != "json"
            or artifact.get("role") != "evaluation"
            or artifact.get("mime_type") != "application/json"
        ):
            raise RegistryError("checkpoint_evaluate artifact linkage is incomplete")
        artifact_path = artifact.get("path")
        artifact_sha = artifact.get("sha256")
        if not isinstance(artifact_path, str) or not isinstance(artifact_sha, str):
            raise RegistryError("checkpoint_evaluate artifact requires path and SHA-256")
        verified_path, _ = self._verify_available_file(
            path=artifact_path,
            expected_sha256=validate_sha256(artifact_sha, field="evaluation_artifact.sha256"),
            expected_bytes=artifact.get("bytes"),
            entity="checkpoint_evaluate artifact",
        )
        try:
            payload = json.loads(verified_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RegistryError("checkpoint_evaluate artifact is not valid JSON") from exc
        if not isinstance(payload, Mapping):
            raise RegistryError("checkpoint_evaluate artifact must be a JSON object")
        if (
            payload.get("evaluation_id") != evaluation_id
            or payload.get("checkpoint_id") != checkpoint_id
            or payload.get("checkpoint_sha256") != checkpoint_sha
            or payload.get("protocol") != protocol
            or payload.get("epsilon") != 0.0
            or payload.get("episode_seeds") != expected_seeds
            or payload.get("episodes") != evaluation.get("episodes")
        ):
            raise RegistryError("checkpoint_evaluate artifact content does not match registry")
        config = payload.get("config")
        if not isinstance(config, Mapping) or json_digest(config) != run.get("config_digest"):
            raise RegistryError("checkpoint_evaluate artifact config digest does not match run")

    def _assert_completed_evidence(self, run_id: str) -> None:
        """Fail closed unless a completed run has linked model evidence."""

        run = self.get_run(run_id)
        if run is None:
            raise RegistryError(f"unknown run: {run_id}")
        if (
            not run.get("config_digest")
            or not run.get("source_digest")
            or not run.get("runtime_digest")
        ):
            raise RegistryError("completed runs require config/source/runtime digests")
        spec = run.get("spec") if isinstance(run.get("spec"), Mapping) else {}
        profile = spec.get("profile")
        artifact = self.connection.execute(
            "SELECT 1 FROM artifacts WHERE run_id = ? AND immutable_bool = 1 LIMIT 1", (run_id,)
        ).fetchone()
        if profile == "preflight":
            if artifact is None:
                raise RegistryError("completed runs require at least one immutable artifact")
            if not any(item.get("role") == "preflight" for item in self.list_artifacts(run_id)):
                raise RegistryError("completed preflight requires its registered result artifact")
            return
        if profile == "random_evaluate":
            if artifact is None:
                raise RegistryError("completed runs require at least one immutable artifact")
            if not any(item.get("policy") == "random" for item in self.list_evaluations(run_id)):
                raise RegistryError("completed random profile requires a random evaluation")
            return
        if profile == "checkpoint_evaluate":
            if artifact is None:
                raise RegistryError("completed runs require at least one immutable artifact")
            self._assert_checkpoint_evaluation_evidence(run)
            return
        checkpoint = self.connection.execute(
            "SELECT 1 FROM checkpoints WHERE run_id = ? AND status = 'completed' LIMIT 1",
            (run_id,),
        ).fetchone()
        if checkpoint is None:
            raise RegistryError("completed training profile requires a checkpoint")
        if artifact is None:
            raise RegistryError("completed runs require at least one immutable artifact")
        if profile in {"smoke_train", *PIPELINE_PROFILES}:
            metrics = self.list_metrics(run_id)
            if not metrics:
                raise RegistryError("completed training profile requires validated metrics")
            terminals = [
                event
                for event in metrics
                if event.get("type") in {"complete", "bounded_stop", "failed", "interrupted"}
            ]
            if len(terminals) != 1 or terminals[0].get("type") not in {
                "complete",
                "bounded_stop",
            }:
                raise RegistryError(
                    "completed training profile requires exactly one successful terminal metric"
                )
            terminal = terminals[0]
            expected_training_complete = terminal["type"] == "complete"
            checkpoint_records = [
                item for item in self.list_checkpoints(run_id) if item.get("status") == "completed"
            ]
            matching_checkpoint = next(
                (
                    item
                    for item in checkpoint_records
                    if item.get("step") == terminal.get("step")
                    and item.get("training_complete") is expected_training_complete
                ),
                None,
            )
            if matching_checkpoint is None:
                raise RegistryError(
                    "terminal metrics step/status must match a registered completed checkpoint"
                )
        if profile == "smoke_train":
            return
        complete_checkpoints = self.connection.execute(
            "SELECT * FROM checkpoints WHERE run_id = ? AND status = 'completed' "
            "AND training_complete_bool = 1 ORDER BY step, checkpoint_id",
            (run_id,),
        ).fetchall()
        if not complete_checkpoints:
            raise RegistryError("completed pipeline requires a training-complete checkpoint")
        if len(complete_checkpoints) != 1:
            raise RegistryError(
                "completed pipeline requires exactly one training-complete checkpoint"
            )
        evaluation = self.connection.execute(
            "SELECT 1 FROM evaluations WHERE run_id = ? AND status IN ('completed', 'imported') LIMIT 1",
            (run_id,),
        ).fetchone()
        if evaluation is None:
            raise RegistryError("completed pipeline requires an evaluation record")
        if profile in PIPELINE_PROFILES:
            self._assert_training_pipeline_evidence(run, _row_to_json(complete_checkpoints[0]))

    def assert_run_complete(self, run_id: str) -> dict[str, Any]:
        """Validate and return a completed run's JSON-safe record."""

        run_id = validate_id(run_id, field="run_id")
        run = self.get_run(run_id)
        if run is None:
            raise RegistryError(f"unknown run: {run_id}")
        if run["status"] != "completed":
            raise RegistryError("only completed runs can pass the completion gate")
        self._assert_completed_evidence(run_id)
        return run

    def _fetch_one(self, table: str, key: str, value: str) -> dict[str, Any] | None:
        if table not in {"runs", "checkpoints", "evaluations", "models", "artifacts"}:
            raise RegistryError("unknown registry table")
        row = self.connection.execute(f"SELECT * FROM {table} WHERE {key} = ?", (value,)).fetchone()
        return None if row is None else _row_to_json(row)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._fetch_one("runs", "run_id", validate_id(run_id, field="run_id"))

    def get_checkpoint(self, checkpoint_id: str) -> dict[str, Any] | None:
        return self._fetch_one(
            "checkpoints", "checkpoint_id", validate_id(checkpoint_id, field="checkpoint_id")
        )

    def get_evaluation(self, evaluation_id: str) -> dict[str, Any] | None:
        return self._fetch_one(
            "evaluations", "evaluation_id", validate_id(evaluation_id, field="evaluation_id")
        )

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        return self._fetch_one("models", "model_id", validate_id(model_id, field="model_id"))

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        return self._fetch_one(
            "artifacts", "artifact_id", validate_id(artifact_id, field="artifact_id")
        )

    def _list(self, table: str, order_by: str) -> list[dict[str, Any]]:
        if table not in {"runs", "checkpoints", "evaluations", "models", "artifacts"}:
            raise RegistryError("unknown registry table")
        return [
            _row_to_json(row)
            for row in self.connection.execute(f"SELECT * FROM {table} ORDER BY {order_by}")
        ]

    def list_runs(self) -> list[dict[str, Any]]:
        return self._list("runs", "created_at, run_id")

    def list_checkpoints(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is None:
            return self._list("checkpoints", "run_id, step, checkpoint_id")
        validate_id(run_id, field="run_id")
        return [
            _row_to_json(row)
            for row in self.connection.execute(
                "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY step, checkpoint_id", (run_id,)
            )
        ]

    def list_evaluations(
        self,
        run_id: str | None = None,
        checkpoint_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List evaluations with optional run and checkpoint filters.

        Both filters are applied in SQLite so callers cannot accidentally
        select every evaluation while intending to scope a checkpoint.  The
        positional ``run_id`` argument remains compatible with existing
        registry and completion-gate callers.
        """

        if run_id is not None:
            validate_id(run_id, field="run_id")
        if checkpoint_id is not None:
            validate_id(checkpoint_id, field="checkpoint_id")
        clauses: list[str] = []
        params: list[str] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if checkpoint_id is not None:
            clauses.append("checkpoint_id = ?")
            params.append(checkpoint_id)
        query = "SELECT * FROM evaluations"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at, evaluation_id"
        return [_row_to_json(row) for row in self.connection.execute(query, params)]

    def list_models(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is None:
            return self._list("models", "created_at, model_id")
        validate_id(run_id, field="run_id")
        return [
            _row_to_json(row)
            for row in self.connection.execute(
                "SELECT * FROM models WHERE run_id = ? ORDER BY created_at, model_id", (run_id,)
            )
        ]

    def list_artifacts(self, run_id: str | None = None) -> list[dict[str, Any]]:
        if run_id is None:
            return self._list("artifacts", "created_at, artifact_id")
        validate_id(run_id, field="run_id")
        return [
            _row_to_json(row)
            for row in self.connection.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at, artifact_id",
                (run_id,),
            )
        ]

    def list_metrics(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Return events only from a registered, hash-verified metrics artifact."""

        if run_id is None:
            return []
        validate_id(run_id, field="run_id")
        candidates = [
            artifact
            for artifact in self.list_artifacts(run_id)
            if artifact.get("kind") == "jsonl"
            and artifact.get("role") == "training_metrics"
            and artifact.get("available")
        ]
        if not candidates:
            return []
        if len(candidates) != 1:
            raise RegistryError("run has multiple registered training metrics artifacts")
        artifact = candidates[0]
        metrics_path, _ = self._verify_available_file(
            path=str(artifact["path"]),
            expected_sha256=validate_sha256(artifact.get("sha256"), field="metrics.sha256"),
            expected_bytes=artifact.get("bytes"),
            entity="metrics",
        )
        from .evidence import validate_metrics_jsonl

        validate_metrics_jsonl(metrics_path)
        events: list[dict[str, Any]] = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            events.append({"run_id": run_id, **event})
        return events

    def transitions(
        self, *, entity_type: str | None = None, entity_id: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM state_transitions"
        clauses: list[str] = []
        params: list[str] = []
        if entity_type is not None:
            if entity_type not in {"run", "checkpoint", "evaluation", "model", "artifact"}:
                raise RegistryError("unknown transition entity type")
            clauses.append("entity_type = ?")
            params.append(entity_type)
        if entity_id is not None:
            validate_id(entity_id, field="entity_id")
            clauses.append("entity_id = ?")
            params.append(entity_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY transition_id"
        return [_row_to_json(row) for row in self.connection.execute(query, params)]

    def create_run(self, record: Mapping[str, Any]) -> dict[str, Any]:
        _require_fields(record, RUN_FIELDS, entity="run")
        run_id = validate_id(record.get("run_id"), field="run_id")
        status = str(record.get("status", "planned"))
        if status not in STATUSES:
            raise RegistryError(f"invalid run status: {status}")
        algorithm = _require_string(record.get("algorithm"), field="algorithm")
        env_id = _require_string(record.get("env_id"), field="env_id")
        seed = _require_int(record.get("seed"), field="seed")
        device = _require_string(record.get("device"), field="device")
        spec = _json_value(record.get("spec", {}), field="spec")
        runtime = _json_value(record.get("runtime", {}), field="runtime")
        config_digest = _optional_sha(record.get("config_digest"), field="config_digest")
        source_digest = _optional_sha(record.get("source_digest"), field="source_digest")
        runtime_digest = _optional_sha(record.get("runtime_digest"), field="runtime_digest")
        warm_restart = _require_bool(record.get("warm_restart", False), field="warm_restart")
        continuous = _require_bool(
            record.get("continuous_claim_allowed", not warm_restart),
            field="continuous_claim_allowed",
        )
        if warm_restart and continuous:
            raise RegistryError("warm_restart runs cannot allow a continuous claim")
        parent_run_id = record.get("parent_run_id")
        if parent_run_id is not None:
            parent_run_id = validate_id(parent_run_id, field="parent_run_id")
        if warm_restart:
            if parent_run_id is None or self.get_run(parent_run_id) is None:
                raise RegistryError("warm_restart requires a registered parent run")
            resume = spec.get("resume") if isinstance(spec, Mapping) else None
            if not isinstance(resume, Mapping):
                raise RegistryError("warm_restart requires resume boundary provenance")
            parent_checkpoint_sha256 = validate_sha256(
                resume.get("parent_checkpoint_sha256"),
                field="resume.parent_checkpoint_sha256",
            )
            boundary_step = _require_int(
                resume.get("boundary_step"), field="resume.boundary_step", minimum=0
            )
            parent_checkpoint = self.connection.execute(
                "SELECT checkpoint_id, step FROM checkpoints "
                "WHERE run_id = ? AND sha256 = ? AND status = 'completed' "
                "AND available_bool = 1 LIMIT 1",
                (parent_run_id, parent_checkpoint_sha256),
            ).fetchone()
            if parent_checkpoint is None:
                raise RegistryError(
                    "warm_restart SHA must resolve to an available registered parent checkpoint"
                )
            if int(parent_checkpoint["step"]) != boundary_step:
                raise RegistryError(
                    "warm_restart boundary_step must match the registered parent checkpoint"
                )
            if resume.get("replay_state_serialized") is not False:
                raise RegistryError("warm_restart must record replay_state_serialized=false")
            if resume.get("emulator_state_serialized") is not False:
                raise RegistryError("warm_restart must record emulator_state_serialized=false")
            if resume.get("boundary_recorded") is not True:
                raise RegistryError("warm_restart requires an explicit recorded boundary")
        started_at = _require_string(record.get("started_at", utc_now()), field="started_at")
        finished_at = record.get("finished_at")
        if finished_at is not None:
            finished_at = _require_string(finished_at, field="finished_at")
        created_at = _require_string(record.get("created_at", utc_now()), field="created_at")
        updated_at = utc_now()
        if status in TERMINAL_STATUSES:
            if not record.get("command"):
                raise RegistryError("terminal runs require command provenance")
            if config_digest is None or source_digest is None or runtime_digest is None:
                raise RegistryError("terminal runs require config/source/runtime digests")
            if finished_at is None:
                finished_at = created_at
        command = record.get("command")
        if command is not None:
            command = _require_string(command, field="command")
        claim = _json_value(record.get("claim", {}), field="claim")
        limitations = _json_value(record.get("limitations", []), field="limitations")
        notes = _json_value(record.get("notes", {}), field="notes")
        with self.transaction():
            try:
                self.connection.execute(
                    "INSERT INTO runs(run_id, schema_version, status, algorithm, env_id, seed, device, spec_json, "
                    "config_digest, source_digest, runtime_digest, runtime_json, command, started_at, finished_at, "
                    "created_at, updated_at, parent_run_id, warm_restart_bool, continuous_claim_allowed_bool, "
                    "claim_json, limitations_json, notes_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        CURRENT_SCHEMA_VERSION,
                        status,
                        algorithm,
                        env_id,
                        seed,
                        device,
                        json_text(spec, field="spec"),
                        config_digest,
                        source_digest,
                        runtime_digest,
                        json_text(runtime, field="runtime"),
                        command,
                        started_at,
                        finished_at,
                        created_at,
                        updated_at,
                        parent_run_id,
                        int(warm_restart),
                        int(continuous),
                        json_text(claim, field="claim"),
                        json_text(limitations, field="limitations"),
                        json_text(notes, field="notes"),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise RegistryError(f"run already exists or parent is unknown: {run_id}") from exc
            if status == "completed":
                self._assert_completed_evidence(run_id)
            self._record_transition("run", run_id, None, status, reason="created", metadata={})
        return self.get_run(run_id) or {}

    def transition_run(
        self,
        run_id: str,
        status: str,
        *,
        reason: str | None = None,
        metadata: Any = None,
        expected_status: str | None = None,
    ) -> dict[str, Any]:
        run_id = validate_id(run_id, field="run_id")
        if status not in STATUSES:
            raise RegistryError(f"invalid run status: {status}")
        if reason is not None:
            _require_string(reason, field="reason")
        _json_value(metadata or {}, field="transition.metadata")
        with self.transaction():
            row = self.connection.execute(
                "SELECT status FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise RegistryError(f"unknown run: {run_id}")
            current = str(row["status"])
            if expected_status is not None and current != expected_status:
                raise InvalidTransitionError(
                    f"run {run_id} expected {expected_status}, found {current}"
                )
            if status not in RUN_TRANSITIONS[current]:
                raise InvalidTransitionError(
                    f"cannot transition run {run_id}: {current} -> {status}"
                )
            if status == "completed":
                self._assert_completed_evidence(run_id)
            finished_at = utc_now() if status in TERMINAL_STATUSES else None
            self.connection.execute(
                "UPDATE runs SET status = ?, finished_at = COALESCE(?, finished_at), updated_at = ? WHERE run_id = ?",
                (status, finished_at, utc_now(), run_id),
            )
            self._record_transition(
                "run", run_id, current, status, reason=reason, metadata=metadata or {}
            )
        return self.get_run(run_id) or {}

    def _validate_record_status(self, status: Any, *, field: str = "status") -> str:
        status = str(status)
        if status not in STATUSES:
            raise RegistryError(f"invalid {field}: {status}")
        return status

    def _ensure_run(self, run_id: Any) -> str:
        run_id = validate_id(run_id, field="run_id")
        if self.get_run(run_id) is None:
            raise RegistryError(f"unknown run: {run_id}")
        return run_id

    def _verify_available_file(
        self,
        *,
        path: str,
        expected_sha256: str,
        expected_bytes: int | None,
        entity: str,
    ) -> tuple[Path, int]:
        """Resolve and re-hash a local registry file without trusting its record."""

        candidate = _resolve_under(self.project_root, path, field=f"{entity}.path")
        if not candidate.is_file():
            raise RegistryError(f"{entity} file does not exist: {path}")
        actual_sha256 = sha256_file(candidate)
        if actual_sha256 != expected_sha256:
            raise RegistryError(f"{entity} SHA-256 does not match file bytes")
        actual_bytes = candidate.stat().st_size
        if expected_bytes is not None and expected_bytes != actual_bytes:
            raise RegistryError(f"{entity} byte count does not match file")
        return candidate, actual_bytes

    def _validate_trusted_torch_checkpoint(
        self,
        checkpoint_path: Path,
        *,
        step: int,
        status: str,
        training_complete: bool,
        config_digest: str,
    ) -> None:
        """Inspect a locally produced Torch checkpoint and reconcile its envelope."""

        try:
            from .checkpoint import load_checkpoint

            checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        except Exception as exc:
            raise RegistryError("trusted local Torch checkpoint cannot be loaded") from exc

        embedded_step = checkpoint.get("step")
        if not isinstance(embedded_step, int) or isinstance(embedded_step, bool):
            raise RegistryError("checkpoint embedded step must be an integer")
        if embedded_step != step:
            raise RegistryError("checkpoint embedded step does not match registry step")

        embedded_config = checkpoint.get("config")
        if not isinstance(embedded_config, Mapping):
            raise RegistryError("trusted local Torch checkpoint requires embedded config")
        if json_digest(embedded_config) != config_digest:
            raise RegistryError("checkpoint embedded config digest does not match registry")

        training = embedded_config.get("training")
        if not isinstance(training, Mapping):
            raise RegistryError("checkpoint embedded config requires a training section")
        configured_steps = _require_int(
            training.get("total_steps"), field="checkpoint.config.training.total_steps", minimum=1
        )
        extra = checkpoint.get("extra")
        if not isinstance(extra, Mapping):
            raise RegistryError("trusted local Torch checkpoint requires status metadata")
        embedded_status = extra.get("status")
        status_contract = {
            "running": ("running", False),
            "bounded_stop": ("completed", False),
            "complete": ("completed", True),
            "failed": ("failed", False),
            "interrupted": ("interrupted", False),
        }
        if embedded_status not in status_contract:
            raise RegistryError("checkpoint embedded status is invalid")
        expected_status, expected_training_complete = status_contract[str(embedded_status)]
        if status != expected_status:
            raise RegistryError("checkpoint embedded status does not match registry status")
        if training_complete is not expected_training_complete:
            raise RegistryError(
                "checkpoint training_complete does not match embedded checkpoint status"
            )
        if training_complete and step < configured_steps:
            raise RegistryError("training-complete checkpoint step is below configured total steps")
        if embedded_status == "bounded_stop" and step >= configured_steps:
            raise RegistryError("bounded-stop checkpoint reached the configured total steps")

        embedded_configured_steps = extra.get("configured_total_steps")
        if embedded_configured_steps is not None:
            embedded_configured_steps = _require_int(
                embedded_configured_steps,
                field="checkpoint.extra.configured_total_steps",
                minimum=1,
            )
            if embedded_configured_steps != configured_steps:
                raise RegistryError(
                    "checkpoint configured total steps do not match embedded config"
                )

    def _validate_evaluation_episodes(
        self,
        episodes: list[Any],
        episode_seeds: list[int],
        supplied_aggregate: Any,
    ) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
        """Validate raw episode records and derive one canonical aggregate."""

        normalized: list[dict[str, Any]] = []
        for expected_episode, (item, explicit_seed) in enumerate(
            zip(episodes, episode_seeds, strict=True), start=1
        ):
            if not isinstance(item, Mapping):
                raise RegistryError("each evaluation episode must be an object")
            _require_fields(item, EPISODE_FIELDS, entity="evaluation episode")
            episode = _require_int(item.get("episode"), field="episode", minimum=1)
            if episode != expected_episode:
                raise RegistryError("evaluation episode numbers must be contiguous")
            episode_seed = _require_int(item.get("seed", explicit_seed), field="episode.seed")
            if episode_seed != explicit_seed:
                raise RegistryError("episode seed does not match episode_seeds")
            reward = _require_finite_number(item.get("reward"), field="episode.reward")
            length = _require_int(item.get("length"), field="episode.length", minimum=1)
            terminated = _require_bool(item.get("terminated"), field="episode.terminated")
            truncated = _require_bool(item.get("truncated"), field="episode.truncated")
            if terminated == truncated:
                raise RegistryError(
                    "each evaluation episode must end by exactly one terminal boundary"
                )
            normalized.append(
                {
                    "episode": episode,
                    "seed": episode_seed,
                    "reward": reward,
                    "length": length,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )

        rewards = [item["reward"] for item in normalized]
        lengths = [float(item["length"]) for item in normalized]
        terminated_count = sum(1 for item in normalized if item["terminated"])
        truncated_count = sum(1 for item in normalized if item["truncated"])
        episode_count = len(normalized)
        derived: dict[str, float | int] = {
            "episodes": episode_count,
            "mean_reward": fmean(rewards),
            "std_reward": pstdev(rewards) if episode_count > 1 else 0.0,
            "std_reward_population": pstdev(rewards) if episode_count > 1 else 0.0,
            "min_reward": min(rewards),
            "max_reward": max(rewards),
            "mean_length": fmean(lengths),
            "std_length": pstdev(lengths) if episode_count > 1 else 0.0,
            "std_length_population": pstdev(lengths) if episode_count > 1 else 0.0,
            "total_reward": sum(rewards),
            "terminated_count": terminated_count,
            "truncated_count": truncated_count,
            "terminated_rate": terminated_count / episode_count,
            "truncated_rate": truncated_count / episode_count,
        }

        aggregate = _require_mapping(supplied_aggregate, field="aggregate")
        _require_fields(aggregate, AGGREGATE_FIELDS, entity="evaluation aggregate")
        for required in ("mean_reward",):
            if required not in aggregate:
                raise RegistryError(f"evaluation aggregate missing {required}")
        if not {
            "std_reward",
            "std_reward_population",
            "population_std_reward",
        }.intersection(aggregate):
            raise RegistryError("evaluation aggregate missing population reward standard deviation")
        for key, supplied in aggregate.items():
            derived_key = "std_reward" if key == "population_std_reward" else key
            if derived_key in {"episodes", "terminated_count", "truncated_count"}:
                actual = _require_int(supplied, field=f"aggregate.{key}", minimum=0)
                if actual != derived[derived_key]:
                    raise RegistryError(f"evaluation aggregate mismatch for {key}")
            else:
                actual = _require_finite_number(supplied, field=f"aggregate.{key}")
                if not math.isclose(
                    actual, float(derived[derived_key]), rel_tol=1e-9, abs_tol=1e-9
                ):
                    raise RegistryError(f"evaluation aggregate mismatch for {key}")
        return normalized, derived

    def create_checkpoint(self, record: Mapping[str, Any]) -> dict[str, Any]:
        _require_fields(record, CHECKPOINT_FIELDS, entity="checkpoint")
        checkpoint_id = validate_id(record.get("checkpoint_id"), field="checkpoint_id")
        run_id = self._ensure_run(record.get("run_id"))
        status = self._validate_record_status(record.get("status", "planned"))
        step = _require_int(record.get("step"), field="step", minimum=0)
        training_complete = _require_bool(
            record.get("training_complete", False), field="training_complete"
        )
        path = _optional_path(record.get("path"), field="checkpoint.path")
        available = _require_bool(record.get("available", path is not None), field="available")
        sha256 = validate_sha256(record.get("sha256"), field="checkpoint.sha256")
        byte_count = record.get("bytes")
        if byte_count is not None:
            byte_count = _require_int(byte_count, field="bytes", minimum=0)
        if available and path is None:
            raise RegistryError("available checkpoint requires a path")
        if status in TERMINAL_STATUSES and status != "imported" and not available:
            raise RegistryError("non-imported terminal checkpoint must be available")
        config_digest = _optional_sha(record.get("config_digest"), field="config_digest")
        source_digest = _optional_sha(record.get("source_digest"), field="source_digest")
        checkpoint_format = _require_string(record.get("format", "torch"), field="format")
        parent_id = record.get("parent_checkpoint_id")
        if parent_id is not None:
            parent_id = validate_id(parent_id, field="parent_checkpoint_id")
            if self.get_checkpoint(parent_id) is None:
                raise RegistryError(f"unknown parent checkpoint: {parent_id}")
        metadata = _json_value(record.get("metadata", {}), field="checkpoint.metadata")
        created_at = _require_string(record.get("created_at", utc_now()), field="created_at")
        run = self.get_run(run_id)
        if run is None:  # guarded by _ensure_run; retained as a fail-closed invariant
            raise RegistryError(f"unknown run: {run_id}")
        if config_digest is None and run.get("config_digest") is not None:
            config_digest = validate_sha256(run["config_digest"], field="run.config_digest")
        if source_digest is None and run.get("source_digest") is not None:
            source_digest = validate_sha256(run["source_digest"], field="run.source_digest")
        if config_digest is not None and run.get("config_digest") not in {None, config_digest}:
            raise RegistryError("checkpoint config digest does not match run")
        if source_digest is not None and run.get("source_digest") not in {None, source_digest}:
            raise RegistryError("checkpoint source digest does not match run")
        if available:
            if config_digest is None or source_digest is None:
                raise RegistryError("available checkpoints require config and source digests")
            checkpoint_path, byte_count = self._verify_available_file(
                path=path or "",
                expected_sha256=sha256,
                expected_bytes=byte_count,
                entity="checkpoint",
            )
            if checkpoint_format == "torch" and metadata.get("trusted_local_artifact") is True:
                self._validate_trusted_torch_checkpoint(
                    checkpoint_path,
                    step=step,
                    status=status,
                    training_complete=training_complete,
                    config_digest=config_digest,
                )
        with self.transaction():
            try:
                self.connection.execute(
                    "INSERT INTO checkpoints(checkpoint_id, run_id, schema_version, status, step, training_complete_bool, "
                    "path, available_bool, sha256, bytes, config_digest, source_digest, format, parent_checkpoint_id, "
                    "metadata_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        checkpoint_id,
                        run_id,
                        CURRENT_SCHEMA_VERSION,
                        status,
                        step,
                        int(training_complete),
                        path,
                        int(available),
                        sha256,
                        byte_count,
                        config_digest,
                        source_digest,
                        checkpoint_format,
                        parent_id,
                        json_text(metadata, field="checkpoint.metadata"),
                        created_at,
                        utc_now(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise RegistryError(
                    f"checkpoint already exists or violates a reference: {checkpoint_id}"
                ) from exc
            self._record_transition(
                "checkpoint", checkpoint_id, None, status, reason="created", metadata={}
            )
        return self.get_checkpoint(checkpoint_id) or {}

    def create_model(self, record: Mapping[str, Any]) -> dict[str, Any]:
        _require_fields(record, MODEL_FIELDS, entity="model")
        model_id = validate_id(record.get("model_id"), field="model_id")
        run_id = self._ensure_run(record.get("run_id"))
        checkpoint_id = record.get("checkpoint_id")
        if checkpoint_id is not None:
            checkpoint_id = validate_id(checkpoint_id, field="checkpoint_id")
            if self.get_checkpoint(checkpoint_id) is None:
                raise RegistryError(f"unknown checkpoint: {checkpoint_id}")
        status = self._validate_record_status(record.get("status", "planned"))
        name = _require_string(record.get("name"), field="name")
        path = _optional_path(record.get("path"), field="model.path")
        available = _require_bool(record.get("available", path is not None), field="available")
        if available and path is None:
            raise RegistryError("available model requires a path")
        sha256 = _optional_sha(record.get("sha256"), field="model.sha256")
        config_digest = _optional_sha(record.get("config_digest"), field="config_digest")
        source_digest = _optional_sha(record.get("source_digest"), field="source_digest")
        metadata = _json_value(record.get("metadata", {}), field="model.metadata")
        created_at = _require_string(record.get("created_at", utc_now()), field="created_at")
        with self.transaction():
            try:
                self.connection.execute(
                    "INSERT INTO models(model_id, run_id, checkpoint_id, schema_version, status, name, path, available_bool, "
                    "sha256, config_digest, source_digest, metadata_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        model_id,
                        run_id,
                        checkpoint_id,
                        CURRENT_SCHEMA_VERSION,
                        status,
                        name,
                        path,
                        int(available),
                        sha256,
                        config_digest,
                        source_digest,
                        json_text(metadata, field="model.metadata"),
                        created_at,
                        utc_now(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise RegistryError(
                    f"model already exists or violates a reference: {model_id}"
                ) from exc
            self._record_transition("model", model_id, None, status, reason="created", metadata={})
        return self.get_model(model_id) or {}

    def create_artifact(self, record: Mapping[str, Any]) -> dict[str, Any]:
        _require_fields(record, ARTIFACT_FIELDS, entity="artifact")
        artifact_id = validate_id(record.get("artifact_id"), field="artifact_id")
        run_id = self._ensure_run(record.get("run_id"))
        checkpoint_id = record.get("checkpoint_id")
        evaluation_id = record.get("evaluation_id")
        model_id = record.get("model_id")
        for value, field in (
            (checkpoint_id, "checkpoint_id"),
            (evaluation_id, "evaluation_id"),
            (model_id, "model_id"),
        ):
            if value is not None:
                validate_id(value, field=field)
        if checkpoint_id is not None and self.get_checkpoint(checkpoint_id) is None:
            raise RegistryError(f"unknown checkpoint: {checkpoint_id}")
        if evaluation_id is not None and self.get_evaluation(evaluation_id) is None:
            raise RegistryError(f"unknown evaluation: {evaluation_id}")
        if model_id is not None and self.get_model(model_id) is None:
            raise RegistryError(f"unknown model: {model_id}")
        status = self._validate_record_status(record.get("status", "completed"))
        kind = _require_string(record.get("kind"), field="kind")
        role = _require_string(record.get("role", "evidence"), field="role")
        path = safe_relative_path(record.get("path"), field="artifact.path")
        available = _require_bool(record.get("available", True), field="available")
        expected_sha = validate_sha256(record.get("sha256"), field="artifact.sha256")
        byte_count = record.get("bytes")
        if byte_count is not None:
            byte_count = _require_int(byte_count, field="bytes", minimum=0)
        candidate = _resolve_under(self.project_root, path, field="artifact.path")
        if candidate.exists():
            if not candidate.is_file():
                raise RegistryError("artifact path must point to a file")
            actual_sha = sha256_file(candidate)
            if actual_sha != expected_sha:
                raise RegistryError("artifact SHA-256 does not match file bytes")
            actual_bytes = candidate.stat().st_size
            if byte_count is not None and byte_count != actual_bytes:
                raise RegistryError("artifact byte count does not match file")
            byte_count = actual_bytes
            available = True
        elif available:
            raise RegistryError(f"artifact file does not exist: {path}")
        mime_type = _require_string(
            record.get("mime_type", "application/octet-stream"), field="mime_type"
        )
        immutable = _require_bool(record.get("immutable", True), field="immutable")
        metadata = _json_value(record.get("metadata", {}), field="artifact.metadata")
        created_at = _require_string(record.get("created_at", utc_now()), field="created_at")
        with self.transaction():
            try:
                self.connection.execute(
                    "INSERT INTO artifacts(artifact_id, run_id, checkpoint_id, evaluation_id, model_id, schema_version, status, "
                    "kind, role, path, available_bool, sha256, bytes, mime_type, immutable_bool, metadata_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        artifact_id,
                        run_id,
                        checkpoint_id,
                        evaluation_id,
                        model_id,
                        CURRENT_SCHEMA_VERSION,
                        status,
                        kind,
                        role,
                        path,
                        int(available),
                        expected_sha,
                        byte_count,
                        mime_type,
                        int(immutable),
                        json_text(metadata, field="artifact.metadata"),
                        created_at,
                        utc_now(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise RegistryError(
                    f"artifact already exists or violates a reference: {artifact_id}"
                ) from exc
            self._record_transition(
                "artifact", artifact_id, None, status, reason="created", metadata={}
            )
        return self.get_artifact(artifact_id) or {}

    def create_evaluation(self, record: Mapping[str, Any]) -> dict[str, Any]:
        _require_fields(record, EVALUATION_FIELDS, entity="evaluation")
        evaluation_id = validate_id(record.get("evaluation_id"), field="evaluation_id")
        run_id = self._ensure_run(record.get("run_id"))
        run = self.get_run(run_id)
        if run is None:  # guarded by _ensure_run; retained as a fail-closed invariant
            raise RegistryError(f"unknown run: {run_id}")
        checkpoint_id = record.get("checkpoint_id")
        checkpoint: dict[str, Any] | None = None
        if checkpoint_id is not None:
            checkpoint_id = validate_id(checkpoint_id, field="checkpoint_id")
            checkpoint = self.get_checkpoint(checkpoint_id)
            if checkpoint is None:
                raise RegistryError(f"unknown checkpoint: {checkpoint_id}")
            if checkpoint["run_id"] != run_id:
                spec = run.get("spec") if isinstance(run.get("spec"), Mapping) else {}
                if (
                    spec.get("profile") != "checkpoint_evaluate"
                    or spec.get("target_checkpoint_id") != checkpoint_id
                    or spec.get("target_run_id") != checkpoint.get("run_id")
                ):
                    raise RegistryError(
                        "cross-run evaluation requires the checkpoint_evaluate profile "
                        "and an exact registered target"
                    )
        status = self._validate_record_status(record.get("status", "completed"))
        policy = _require_string(record.get("policy"), field="policy")
        if policy == "checkpoint" and checkpoint_id is None:
            raise RegistryError("checkpoint evaluations require checkpoint_id")
        if policy == "random" and checkpoint_id is not None:
            raise RegistryError("random evaluations cannot reference a checkpoint")
        env_id = _require_string(record.get("env_id"), field="env_id")
        config_digest = validate_sha256(record.get("config_digest"), field="config_digest")
        source_digest = _optional_sha(record.get("source_digest"), field="source_digest")
        if run.get("env_id") != env_id:
            raise RegistryError("evaluation environment does not match run")
        if run.get("config_digest") not in {None, config_digest}:
            raise RegistryError("evaluation config digest does not match run")
        if source_digest is not None and run.get("source_digest") not in {None, source_digest}:
            raise RegistryError("evaluation source digest does not match run")
        if checkpoint is not None:
            if checkpoint.get("config_digest") != config_digest:
                raise RegistryError("evaluation config digest does not match checkpoint")
            if checkpoint.get("status") not in {"completed", "imported"}:
                raise RegistryError("evaluation requires a completed or imported checkpoint")
            if checkpoint.get("available"):
                checkpoint_path = checkpoint.get("path")
                if not isinstance(checkpoint_path, str):
                    raise RegistryError("available checkpoint record requires a path")
                self._verify_available_file(
                    path=checkpoint_path,
                    expected_sha256=validate_sha256(
                        checkpoint.get("sha256"), field="checkpoint.sha256"
                    ),
                    expected_bytes=checkpoint.get("bytes"),
                    entity="checkpoint",
                )
        seed = _require_int(record.get("seed"), field="seed")
        episode_seeds = record.get("episode_seeds")
        if not isinstance(episode_seeds, list) or not episode_seeds:
            raise RegistryError("episode_seeds must be a non-empty list")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in episode_seeds):
            raise RegistryError("episode_seeds must contain integers")
        if episode_seeds[0] != seed:
            raise RegistryError("evaluation seed must equal the first explicit episode seed")
        if len(set(episode_seeds)) != len(episode_seeds):
            raise RegistryError("episode_seeds must be unique")
        episodes = record.get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise RegistryError("episodes must be a non-empty list")
        episodes_requested = _require_int(
            record.get("episodes_requested", len(episode_seeds)),
            field="episodes_requested",
            minimum=1,
        )
        episodes_completed = _require_int(
            record.get("episodes_completed", len(episodes)), field="episodes_completed", minimum=0
        )
        if episodes_completed != len(episodes) or episodes_completed != len(episode_seeds):
            raise RegistryError("evaluation episode counts do not reconcile")
        if status in {"completed", "imported"} and episodes_completed != episodes_requested:
            raise RegistryError("completed evaluation cannot be partial or truncated")
        normalized_episodes, aggregate = self._validate_evaluation_episodes(
            episodes, episode_seeds, record.get("aggregate")
        )
        # Store the canonical recomputation so every dashboard/report receives
        # population statistics and terminal counters from the raw episodes,
        # never from manually selected summary values.
        aggregate = _json_value(aggregate, field="aggregate")
        epsilon = _require_finite_number(record.get("epsilon"), field="epsilon")
        if not 0.0 <= epsilon <= 1.0:
            raise RegistryError("epsilon must be between 0 and 1")
        if policy == "checkpoint" and epsilon != 0.0:
            raise RegistryError("checkpoint evaluations require epsilon=0")
        device = _require_string(record.get("device"), field="device")
        reward_semantics = _json_value(record.get("reward_semantics", {}), field="reward_semantics")
        runtime = _json_value(record.get("runtime", {}), field="runtime")
        limitations = _json_value(record.get("limitations", []), field="limitations")
        artifact_ids = record.get("artifact_ids", [])
        if not isinstance(artifact_ids, list) or any(
            not isinstance(value, str) for value in artifact_ids
        ):
            raise RegistryError("artifact_ids must be a list of strings")
        for artifact_id in artifact_ids:
            validate_id(artifact_id, field="artifact_id")
        command = record.get("command")
        if command is not None:
            command = _require_string(command, field="command")
        created_at = _require_string(record.get("created_at", utc_now()), field="created_at")
        with self.transaction():
            try:
                self.connection.execute(
                    "INSERT INTO evaluations(evaluation_id, run_id, checkpoint_id, schema_version, status, policy, env_id, "
                    "config_digest, source_digest, seed, episode_seeds_json, episodes_json, episodes_requested, episodes_completed, "
                    "epsilon, device, aggregate_json, reward_semantics_json, runtime_json, command, limitations_json, artifact_ids_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        evaluation_id,
                        run_id,
                        checkpoint_id,
                        CURRENT_SCHEMA_VERSION,
                        status,
                        policy,
                        env_id,
                        config_digest,
                        source_digest,
                        seed,
                        json_text(episode_seeds, field="episode_seeds"),
                        json_text(normalized_episodes, field="episodes"),
                        episodes_requested,
                        episodes_completed,
                        epsilon,
                        device,
                        json_text(aggregate, field="aggregate"),
                        json_text(reward_semantics, field="reward_semantics"),
                        json_text(runtime, field="runtime"),
                        command,
                        json_text(limitations, field="limitations"),
                        json_text(artifact_ids, field="artifact_ids"),
                        created_at,
                        utc_now(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise RegistryError(
                    f"evaluation already exists or violates a reference: {evaluation_id}"
                ) from exc
            self._record_transition(
                "evaluation", evaluation_id, None, status, reason="created", metadata={}
            )
        return self.get_evaluation(evaluation_id) or {}


def open_registry(
    path: str | Path = DEFAULT_REGISTRY_PATH, *, project_root: str | Path | None = None
) -> Registry:
    """Open or initialize a registry database."""

    return Registry(path, project_root=project_root)


def init_registry(
    path: str | Path = DEFAULT_REGISTRY_PATH, *, project_root: str | Path | None = None
) -> Registry:
    """Explicit alias for open_registry used by setup and tests."""

    return open_registry(path, project_root=project_root)
