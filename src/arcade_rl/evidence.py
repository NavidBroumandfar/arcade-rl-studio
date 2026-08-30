"""Evidence validation and import for curated, public-safe run records.

This module intentionally does not copy checkpoints.  A historical evaluation
can therefore remain useful and auditable while clearly reporting that the
model bytes are unavailable in the public-safe project.
"""

# ruff: noqa: E501

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from .registry import (
    Registry,
    RegistryError,
    json_digest,
    open_registry,
    safe_relative_path,
    sha256_file,
    validate_id,
    validate_sha256,
)

EVALUATION_FIELDS = frozenset(
    {
        "aggregate",
        "checkpoint",
        "checkpoint_sha256",
        "checkpoint_status",
        "checkpoint_step",
        "checkpoint_training_complete",
        "config",
        "configured_total_steps",
        "device",
        "env_id",
        "episodes",
        "evaluation_complete",
        "policy",
        "runtime_versions",
        "seed",
    }
)
EPISODE_FIELDS = frozenset({"episode", "length", "reward", "terminated", "truncated"})
CONFIG_FIELDS = {
    "environment": frozenset(
        {
            "env_id",
            "frame_skip",
            "frame_stack",
            "screen_size",
            "noop_max",
            "repeat_action_probability",
            "terminal_on_life_loss",
            "clip_reward",
        }
    ),
    "training": frozenset(
        {
            "seed",
            "total_steps",
            "learning_starts",
            "train_frequency",
            "batch_size",
            "gamma",
            "learning_rate",
            "replay_capacity",
            "target_update_frequency",
            "checkpoint_frequency",
            "epsilon_start",
            "epsilon_end",
            "epsilon_decay_steps",
            "max_grad_norm",
        }
    ),
    "evaluation": frozenset({"episodes", "epsilon", "seed"}),
}
MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "algorithm",
        "env_id",
        "seed",
        "device",
        "source_provenance_path",
        "checkpoint",
        "evaluation_files",
        "supporting_artifacts",
        "limitations",
        "claim",
    }
)
MANIFEST_CHECKPOINT_FIELDS = frozenset(
    {
        "checkpoint_id",
        "sha256",
        "step",
        "status",
        "training_complete",
        "path",
        "available",
        "format",
    }
)
MANIFEST_EVALUATION_FIELDS = frozenset({"evaluation_id", "path", "sha256", "policy", "artifact_id"})
MANIFEST_ARTIFACT_FIELDS = frozenset(
    {"artifact_id", "path", "sha256", "kind", "role", "mime_type", "evaluation_id"}
)
METRIC_FIELDS = {
    "episode": frozenset(
        {"type", "episode", "step", "reward", "length", "terminated", "truncated"}
    ),
    "update": frozenset({"type", "step", "epsilon", "loss", "replay_size"}),
    "checkpoint": frozenset({"type", "step", "path"}),
    "resume_boundary": frozenset(
        {"type", "status", "step", "episode", "checkpoint", "warmup_transitions", "warmup_required"}
    ),
    "complete": frozenset(
        {
            "type",
            "status",
            "step",
            "updates",
            "episodes",
            "configured_total_steps",
            "target_steps",
            "path",
        }
    ),
    "bounded_stop": frozenset(
        {
            "type",
            "status",
            "step",
            "updates",
            "episodes",
            "configured_total_steps",
            "target_steps",
            "path",
        }
    ),
    "failed": frozenset({"type", "status", "step", "error"}),
    "interrupted": frozenset({"type", "status", "step", "reason"}),
}


class EvidenceError(RegistryError):
    """Raised when evidence is malformed, inconsistent, or unsafe to import."""


def _unknown(record: Mapping[str, Any], allowed: frozenset[str], *, entity: str) -> None:
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise EvidenceError(f"unknown {entity} field(s): {', '.join(unknown)}")


def _required_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise EvidenceError(f"{field} must be a non-empty string")
    return value


def _integer(value: Any, *, field: str, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise EvidenceError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise EvidenceError(f"{field} must be >= {minimum}")
    return value


def _number(value: Any, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise EvidenceError(f"{field} must be a finite number")
    return float(value)


def _bool(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise EvidenceError(f"{field} must be boolean")
    return value


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"cannot load JSON evidence: {path}") from exc
    if not isinstance(value, Mapping):
        raise EvidenceError(f"evidence root must be an object: {path}")
    return value


def _validate_config(config: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(config, Mapping):
        raise EvidenceError("evaluation.config must be an object")
    if set(config) != set(CONFIG_FIELDS):
        raise EvidenceError(
            "evaluation.config must contain exactly environment, training, evaluation"
        )
    result: dict[str, dict[str, Any]] = {}
    for section, allowed in CONFIG_FIELDS.items():
        value = config[section]
        if not isinstance(value, Mapping):
            raise EvidenceError(f"evaluation.config.{section} must be an object")
        _unknown(value, allowed, entity=f"config.{section}")
        result[section] = dict(value)
    if result["environment"].get("env_id") != result["evaluation"].get(
        "env_id", result["environment"].get("env_id")
    ):
        # Evaluation config normally has no env_id; this branch only guards an
        # accidentally inserted value if a future source format adds one.
        raise EvidenceError("environment and evaluation config disagree on env_id")
    return result


def _aggregate(episodes: list[dict[str, Any]]) -> dict[str, float | int]:
    rewards = [float(item["reward"]) for item in episodes]
    lengths = [float(item["length"]) for item in episodes]
    terminated = sum(1 for item in episodes if item["terminated"])
    truncated = sum(1 for item in episodes if item["truncated"])
    return {
        "episodes": len(episodes),
        "mean_reward": fmean(rewards),
        "std_reward": pstdev(rewards) if len(rewards) > 1 else 0.0,
        "min_reward": min(rewards),
        "max_reward": max(rewards),
        "mean_length": fmean(lengths),
        "std_length": pstdev(lengths) if len(lengths) > 1 else 0.0,
        "total_reward": sum(rewards),
        "terminated_count": terminated,
        "truncated_count": truncated,
        "terminated_rate": terminated / len(episodes),
        "truncated_rate": truncated / len(episodes),
    }


def load_evaluation(path: str | Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Load and validate one evaluation JSON, deriving explicit episode seeds.

    The source artifacts predate the registry and contain only a base seed.  The
    evaluator's documented seed schedule is base seed plus zero-based episode
    index, so the normalized record exposes those derived seeds explicitly.
    """

    evidence_path = Path(path)
    if not evidence_path.is_file():
        raise EvidenceError(f"evaluation file does not exist: {evidence_path}")
    actual_sha = sha256_file(evidence_path)
    if expected_sha256 is not None and actual_sha != validate_sha256(
        expected_sha256, field="expected_sha256"
    ):
        raise EvidenceError(f"evaluation SHA-256 mismatch: {evidence_path}")
    raw = _load_json(evidence_path)
    _unknown(raw, EVALUATION_FIELDS, entity="evaluation")
    policy = _required_string(raw.get("policy"), field="policy")
    if policy not in {"random", "checkpoint"}:
        raise EvidenceError("evaluation.policy must be random or checkpoint")
    env_id = _required_string(raw.get("env_id"), field="env_id")
    seed = _integer(raw.get("seed"), field="seed")
    config = _validate_config(raw.get("config"))
    if config["environment"].get("env_id") != env_id:
        raise EvidenceError("evaluation env_id does not match config")
    runtime = raw.get("runtime_versions")
    if not isinstance(runtime, Mapping):
        raise EvidenceError("evaluation.runtime_versions must be an object")
    episodes_raw = raw.get("episodes")
    if not isinstance(episodes_raw, list) or not episodes_raw:
        raise EvidenceError("evaluation.episodes must be a non-empty list")
    episodes: list[dict[str, Any]] = []
    for expected_index, item in enumerate(episodes_raw, start=1):
        if not isinstance(item, Mapping):
            raise EvidenceError("each evaluation episode must be an object")
        _unknown(item, EPISODE_FIELDS, entity="episode")
        episode = _integer(item.get("episode"), field="episode", minimum=1)
        if episode != expected_index:
            raise EvidenceError("evaluation episode numbers must be contiguous")
        length = _integer(item.get("length"), field="episode.length", minimum=1)
        reward = _number(item.get("reward"), field="episode.reward")
        terminated = _bool(item.get("terminated"), field="episode.terminated")
        truncated = _bool(item.get("truncated"), field="episode.truncated")
        if terminated == truncated:
            raise EvidenceError("each episode must end by exactly one of terminated or truncated")
        episodes.append(
            {
                "episode": episode,
                "seed": seed + episode - 1,
                "reward": reward,
                "length": length,
                "terminated": terminated,
                "truncated": truncated,
            }
        )
    aggregate_source = raw.get("aggregate")
    if not isinstance(aggregate_source, Mapping):
        raise EvidenceError("evaluation.aggregate must be an object")
    expected = _aggregate(episodes)
    for key in (
        "episodes",
        "mean_reward",
        "std_reward",
        "min_reward",
        "max_reward",
        "mean_length",
        "std_length",
        "total_reward",
    ):
        if key not in aggregate_source:
            raise EvidenceError(f"evaluation.aggregate missing {key}")
        actual = aggregate_source[key]
        if key == "episodes":
            if actual != expected[key]:
                raise EvidenceError("evaluation aggregate episode count mismatch")
        elif not math.isclose(
            _number(actual, field=f"aggregate.{key}"),
            float(expected[key]),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise EvidenceError(f"evaluation aggregate mismatch for {key}")
    checkpoint_sha = raw.get("checkpoint_sha256")
    checkpoint_step = raw.get("checkpoint_step")
    checkpoint_status = raw.get("checkpoint_status")
    checkpoint_complete = raw.get("checkpoint_training_complete")
    checkpoint_path = raw.get("checkpoint")
    epsilon = config["evaluation"].get("epsilon")
    _number(epsilon, field="config.evaluation.epsilon")
    if policy == "checkpoint":
        if checkpoint_path is None:
            raise EvidenceError("checkpoint evaluation requires checkpoint path")
        safe_relative_path(checkpoint_path, field="evaluation.checkpoint")
        validate_sha256(checkpoint_sha, field="checkpoint_sha256")
        _integer(checkpoint_step, field="checkpoint_step", minimum=0)
        if checkpoint_status not in {"running", "bounded_stop", "complete"}:
            raise EvidenceError("checkpoint_status is invalid")
        _bool(checkpoint_complete, field="checkpoint_training_complete")
        if float(epsilon) != 0.0:
            raise EvidenceError("checkpoint evaluation requires epsilon=0")
    else:
        if any(
            value is not None
            for value in (
                checkpoint_path,
                checkpoint_sha,
                checkpoint_step,
                checkpoint_status,
                checkpoint_complete,
            )
        ):
            raise EvidenceError("random evaluation cannot carry checkpoint provenance")
    evaluation_complete = _bool(raw.get("evaluation_complete"), field="evaluation_complete")
    if not evaluation_complete or len(episodes) != int(config["evaluation"]["episodes"]):
        raise EvidenceError("evaluation completeness does not match configured episode count")
    normalized_aggregate = dict(expected)
    normalized_aggregate["std_reward_population"] = normalized_aggregate["std_reward"]
    normalized_aggregate["std_length_population"] = normalized_aggregate["std_length"]
    return {
        "source_path": str(evidence_path),
        "source_sha256": actual_sha,
        "policy": policy,
        "env_id": env_id,
        "seed": seed,
        "device": _required_string(raw.get("device"), field="device"),
        "config": config,
        "config_digest": json_digest(config),
        "runtime": dict(runtime),
        "runtime_digest": json_digest(runtime),
        "checkpoint": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_step": checkpoint_step,
        "checkpoint_status": checkpoint_status,
        "checkpoint_training_complete": checkpoint_complete,
        "episodes": episodes,
        "episode_seeds": [item["seed"] for item in episodes],
        "episodes_requested": len(episodes),
        "episodes_completed": len(episodes),
        "epsilon": float(epsilon),
        "aggregate": normalized_aggregate,
        "reward_semantics": {
            "training_reward_clipped": bool(config["environment"].get("clip_reward", False)),
            "evaluation_reward_clipped": False,
            "statistics": "population SD (ddof=0)",
        },
        "limitations": [
            "single training seed (42)",
            "ten evaluation episodes",
            "episode seeds derived as base seed plus zero-based episode index",
        ],
    }


def validate_metrics_jsonl(path: str | Path) -> dict[str, Any]:
    """Validate event shape, monotonic steps, and finite training metrics."""

    metrics_path = Path(path)
    if not metrics_path.is_file():
        raise EvidenceError(f"metrics file does not exist: {metrics_path}")
    counts: dict[str, int] = {event_type: 0 for event_type in METRIC_FIELDS}
    last_step = -1
    terminal_events = 0
    finite_losses = 0
    first_returns: list[float] = []
    all_returns: list[float] = []
    try:
        lines = metrics_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvidenceError(f"cannot read metrics file: {metrics_path}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise EvidenceError(f"blank metrics line at {line_number}")
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvidenceError(f"invalid metrics JSON at line {line_number}") from exc
        if not isinstance(event, Mapping):
            raise EvidenceError(f"metrics event at line {line_number} must be an object")
        event_type = event.get("type")
        if event_type not in METRIC_FIELDS:
            raise EvidenceError(f"unknown metrics event type at line {line_number}: {event_type}")
        _unknown(event, METRIC_FIELDS[event_type], entity=f"metrics.{event_type}")
        step = _integer(event.get("step"), field=f"metrics.{event_type}.step", minimum=0)
        if step < last_step:
            raise EvidenceError(f"metrics step decreased at line {line_number}")
        last_step = step
        counts[event_type] += 1
        if event_type == "update":
            _number(event.get("epsilon"), field="metrics.update.epsilon")
            loss = _number(event.get("loss"), field="metrics.update.loss")
            if loss < 0:
                raise EvidenceError("metrics.update.loss must be non-negative")
            _integer(event.get("replay_size"), field="metrics.update.replay_size", minimum=0)
            finite_losses += 1
        elif event_type == "episode":
            _integer(event.get("episode"), field="metrics.episode.episode", minimum=1)
            _integer(event.get("length"), field="metrics.episode.length", minimum=1)
            reward = _number(event.get("reward"), field="metrics.episode.reward")
            terminated = _bool(event.get("terminated"), field="metrics.episode.terminated")
            truncated = _bool(event.get("truncated"), field="metrics.episode.truncated")
            if terminated == truncated:
                raise EvidenceError("metrics episode must end by exactly one boundary")
            all_returns.append(reward)
            if len(first_returns) < 10:
                first_returns.append(reward)
        elif event_type == "checkpoint":
            safe_relative_path(event.get("path"), field="metrics.checkpoint.path")
        elif event_type == "resume_boundary":
            if event.get("status") != "explicit_warm_restart":
                raise EvidenceError("resume boundary must declare explicit_warm_restart")
            _integer(event.get("episode"), field="metrics.resume_boundary.episode", minimum=0)
            safe_relative_path(event.get("checkpoint"), field="metrics.resume_boundary.checkpoint")
            _integer(
                event.get("warmup_transitions"),
                field="metrics.resume_boundary.warmup_transitions",
                minimum=0,
            )
            _integer(
                event.get("warmup_required"),
                field="metrics.resume_boundary.warmup_required",
                minimum=0,
            )
        elif event_type in {"complete", "bounded_stop", "failed", "interrupted"}:
            terminal_events += 1
            if event.get("status") != event_type:
                raise EvidenceError(f"metrics {event_type} status mismatch")
            if event_type in {"complete", "bounded_stop"}:
                safe_relative_path(event.get("path"), field=f"metrics.{event_type}.path")
    if not lines:
        raise EvidenceError("metrics file is empty")
    if terminal_events > 1:
        raise EvidenceError("metrics file contains multiple terminal events")
    return {
        "lines": len(lines),
        "last_step": last_step,
        "counts": counts,
        "finite_loss_count": finite_losses,
        "episode_count": counts["episode"],
        "first_10_mean_return": fmean(first_returns) if first_returns else None,
        "all_returns": all_returns,
        "continuous_claim_allowed": counts["resume_boundary"] == 0,
        "terminal_event_count": terminal_events,
    }


def _manifest(path: Path) -> dict[str, Any]:
    raw = _load_json(path)
    _unknown(raw, MANIFEST_FIELDS, entity="manifest")
    if raw.get("schema_version") != 1:
        raise EvidenceError("unsupported evidence manifest schema")
    validate_id(raw.get("run_id"), field="run_id")
    for field in ("algorithm", "env_id", "device", "source_provenance_path"):
        _required_string(raw.get(field), field=field)
    _integer(raw.get("seed"), field="seed")
    checkpoint = raw.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise EvidenceError("manifest.checkpoint must be an object")
    _unknown(checkpoint, MANIFEST_CHECKPOINT_FIELDS, entity="manifest.checkpoint")
    validate_id(checkpoint.get("checkpoint_id"), field="checkpoint_id")
    validate_sha256(checkpoint.get("sha256"), field="checkpoint.sha256")
    _integer(checkpoint.get("step"), field="checkpoint.step", minimum=0)
    if checkpoint.get("status") not in {"imported", "completed"}:
        raise EvidenceError("manifest checkpoint status must be imported or completed")
    _bool(checkpoint.get("training_complete"), field="checkpoint.training_complete")
    _bool(checkpoint.get("available"), field="checkpoint.available")
    if checkpoint.get("available") and checkpoint.get("path") is None:
        raise EvidenceError("available manifest checkpoint requires path")
    if checkpoint.get("path") is not None:
        safe_relative_path(checkpoint["path"], field="manifest.checkpoint.path")
    evaluation_files = raw.get("evaluation_files")
    if not isinstance(evaluation_files, list) or not evaluation_files:
        raise EvidenceError("manifest.evaluation_files must be a non-empty list")
    for item in evaluation_files:
        if not isinstance(item, Mapping):
            raise EvidenceError("manifest evaluation entries must be objects")
        _unknown(item, MANIFEST_EVALUATION_FIELDS, entity="manifest.evaluation")
        validate_id(item.get("evaluation_id"), field="evaluation_id")
        validate_id(item.get("artifact_id"), field="artifact_id")
        safe_relative_path(item.get("path"), field="manifest.evaluation.path")
        validate_sha256(item.get("sha256"), field="manifest.evaluation.sha256")
        if item.get("policy") not in {"random", "checkpoint"}:
            raise EvidenceError("manifest evaluation policy must be random or checkpoint")
    supporting = raw.get("supporting_artifacts", [])
    if not isinstance(supporting, list):
        raise EvidenceError("manifest.supporting_artifacts must be a list")
    for item in supporting:
        if not isinstance(item, Mapping):
            raise EvidenceError("manifest artifact entries must be objects")
        _unknown(item, MANIFEST_ARTIFACT_FIELDS, entity="manifest.artifact")
        validate_id(item.get("artifact_id"), field="artifact_id")
        safe_relative_path(item.get("path"), field="manifest.artifact.path")
        validate_sha256(item.get("sha256"), field="manifest.artifact.sha256")
        _required_string(item.get("kind"), field="manifest.artifact.kind")
        _required_string(item.get("role"), field="manifest.artifact.role")
        _required_string(item.get("mime_type"), field="manifest.artifact.mime_type")
        if item.get("evaluation_id") is not None:
            validate_id(item["evaluation_id"], field="evaluation_id")
    if not isinstance(raw.get("limitations", []), list) or not all(
        isinstance(v, str) for v in raw.get("limitations", [])
    ):
        raise EvidenceError("manifest.limitations must be a list of strings")
    if not isinstance(raw.get("claim"), Mapping):
        raise EvidenceError("manifest.claim must be an object")
    return dict(raw)


def _ensure_record(
    registry: Registry, getter: Any, creator: Any, record: Mapping[str, Any], *, entity: str
) -> dict[str, Any]:
    identifier = str(record[f"{entity}_id"])
    existing = getter(identifier)
    if existing is None:
        return creator(record)
    stable_fields = {
        key: value for key, value in record.items() if key not in {"created_at", "finished_at"}
    }
    for key, expected in stable_fields.items():
        actual = existing.get(key)
        if actual != expected:
            raise EvidenceError(f"existing {entity} {identifier} differs from bootstrap evidence")
    return existing


def bootstrap_verified_evidence(
    project_root: str | Path,
    *,
    registry_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Import the curated 1M Pong and random evaluations idempotently.

    The checkpoint record preserves the historical SHA-256 and original source
    path as metadata, but deliberately stores no checkpoint file in the project.
    """

    root = Path(project_root).resolve()
    manifest_file = (
        Path(manifest_path) if manifest_path is not None else root / "evidence" / "manifest.json"
    )
    if not manifest_file.is_absolute():
        manifest_file = root / manifest_file
    manifest_file = manifest_file.resolve()
    try:
        manifest_file.relative_to(root)
    except ValueError as exc:
        raise EvidenceError("manifest path must be inside project root") from exc
    manifest = _manifest(manifest_file)
    source_provenance_rel = safe_relative_path(
        manifest["source_provenance_path"], field="source_provenance_path"
    )
    source_provenance = root / source_provenance_rel
    if not source_provenance.is_file():
        raise EvidenceError("source provenance artifact is missing")
    source_digest = sha256_file(source_provenance)
    runtime_values: dict[str, Any] | None = None
    normalized_evaluations: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for item in manifest["evaluation_files"]:
        rel = safe_relative_path(item["path"], field="manifest.evaluation.path")
        evaluation = load_evaluation(root / rel, expected_sha256=item["sha256"])
        if evaluation["policy"] != item["policy"]:
            raise EvidenceError(f"manifest policy mismatch for {item['evaluation_id']}")
        if runtime_values is None:
            runtime_values = evaluation["runtime"]
        normalized_evaluations.append((item, evaluation))
    if not normalized_evaluations:
        raise EvidenceError("manifest has no evaluation evidence")
    final = next(
        (value for item, value in normalized_evaluations if value["policy"] == "checkpoint"), None
    )
    if final is None:
        raise EvidenceError("manifest requires a checkpoint evaluation")
    checkpoint_spec = manifest["checkpoint"]
    if final["checkpoint_sha256"] != checkpoint_spec["sha256"]:
        raise EvidenceError("manifest checkpoint hash does not match evaluation evidence")
    if final["checkpoint_step"] != checkpoint_spec["step"]:
        raise EvidenceError("manifest checkpoint step does not match evaluation evidence")
    if final["checkpoint_training_complete"] != checkpoint_spec["training_complete"]:
        raise EvidenceError("manifest checkpoint completion does not match evaluation evidence")
    config = final["config"]
    config_digest = final["config_digest"]
    runtime = runtime_values or final["runtime"]
    runtime_digest = json_digest(runtime)
    run_id = manifest["run_id"]
    limitations = list(manifest.get("limitations", []))
    limitations.extend(
        [
            "historical source repository was uncommitted at capture time",
            "checkpoint bytes are intentionally not copied into the public-safe project",
            "replay and emulator state were not serialized for any future warm restart",
        ]
    )
    run_record = {
        "run_id": run_id,
        "algorithm": manifest["algorithm"],
        "env_id": manifest["env_id"],
        "status": "imported",
        "seed": manifest["seed"],
        "device": manifest["device"],
        "spec": config,
        "config_digest": config_digest,
        "source_digest": source_digest,
        "runtime_digest": runtime_digest,
        "runtime": runtime,
        "command": "bootstrap_verified_evidence",
        "warm_restart": False,
        "continuous_claim_allowed": True,
        "claim": dict(manifest["claim"]),
        "limitations": limitations,
        "notes": {
            "source_provenance_path": source_provenance_rel,
            "checkpoint_available": False,
            "episode_seed_schedule": "base seed + zero-based episode index",
        },
    }
    registry_file = (
        Path(registry_path) if registry_path is not None else root / "data" / "arcade_rl.sqlite3"
    )
    if not registry_file.is_absolute():
        registry_file = root / registry_file
    with open_registry(registry_file, project_root=root) as registry:
        run = _ensure_record(
            registry, registry.get_run, registry.create_run, run_record, entity="run"
        )
        checkpoint_record = {
            "checkpoint_id": checkpoint_spec["checkpoint_id"],
            "run_id": run_id,
            "status": "imported",
            "step": checkpoint_spec["step"],
            "training_complete": checkpoint_spec["training_complete"],
            "path": None,
            "available": False,
            "sha256": checkpoint_spec["sha256"],
            "bytes": None,
            "config_digest": config_digest,
            "source_digest": source_digest,
            "format": checkpoint_spec.get("format", "torch"),
            "metadata": {
                "source_checkpoint_path": final["checkpoint"],
                "replay_state_serialized": False,
                "emulator_state_serialized": False,
                "warm_restart": False,
                "warm_restart_semantics": "not_applicable_to_continuous_source_run",
            },
        }
        checkpoint = _ensure_record(
            registry,
            registry.get_checkpoint,
            registry.create_checkpoint,
            checkpoint_record,
            entity="checkpoint",
        )
        model_record = {
            "model_id": f"{run_id}-model",
            "run_id": run_id,
            "checkpoint_id": checkpoint["checkpoint_id"],
            "status": "imported",
            "name": "Pong DQN 1M historical checkpoint",
            "path": None,
            "available": False,
            "sha256": checkpoint["sha256"],
            "config_digest": config_digest,
            "source_digest": source_digest,
            "metadata": {"checkpoint_bytes_copied": False, "portfolio_claim": "single-seed only"},
        }
        model = _ensure_record(
            registry, registry.get_model, registry.create_model, model_record, entity="model"
        )
        evaluations: list[dict[str, Any]] = []
        for item, evaluation in normalized_evaluations:
            evaluation_record = {
                "evaluation_id": item["evaluation_id"],
                "run_id": run_id,
                "checkpoint_id": checkpoint["checkpoint_id"]
                if evaluation["policy"] == "checkpoint"
                else None,
                "status": "imported",
                "policy": evaluation["policy"],
                "env_id": evaluation["env_id"],
                "config_digest": evaluation["config_digest"],
                "source_digest": source_digest,
                "seed": evaluation["seed"],
                "episode_seeds": evaluation["episode_seeds"],
                "episodes": evaluation["episodes"],
                "episodes_requested": evaluation["episodes_requested"],
                "episodes_completed": evaluation["episodes_completed"],
                "epsilon": evaluation["epsilon"],
                "device": evaluation["device"],
                "aggregate": evaluation["aggregate"],
                "reward_semantics": evaluation["reward_semantics"],
                "runtime": evaluation["runtime"],
                "command": "bootstrap_verified_evidence",
                "limitations": evaluation["limitations"]
                + ["imported from curated historical evidence"],
                "artifact_ids": [item["artifact_id"]],
            }
            evaluations.append(
                _ensure_record(
                    registry,
                    registry.get_evaluation,
                    registry.create_evaluation,
                    evaluation_record,
                    entity="evaluation",
                )
            )
        artifact_specs = list(manifest.get("supporting_artifacts", []))
        for item in manifest["evaluation_files"]:
            artifact_specs.append(
                {
                    "artifact_id": item["artifact_id"],
                    "path": item["path"],
                    "sha256": item["sha256"],
                    "kind": "json",
                    "role": "evaluation",
                    "mime_type": "application/json",
                    "evaluation_id": item["evaluation_id"],
                }
            )
        artifact_records: list[dict[str, Any]] = []
        for item in artifact_specs:
            artifact_record = {
                "artifact_id": item["artifact_id"],
                "run_id": run_id,
                "evaluation_id": item.get("evaluation_id"),
                "status": "imported",
                "kind": item["kind"],
                "role": item["role"],
                "path": safe_relative_path(item["path"], field="artifact.path"),
                "available": True,
                "sha256": item["sha256"],
                "mime_type": item["mime_type"],
                "immutable": True,
                "metadata": {"curated_public_safe": True},
            }
            artifact_records.append(
                _ensure_record(
                    registry,
                    registry.get_artifact,
                    registry.create_artifact,
                    artifact_record,
                    entity="artifact",
                )
            )
        artifact_by_id = {artifact["artifact_id"]: artifact for artifact in artifact_records}
        for evaluation in evaluations:
            for artifact_id in evaluation["artifact_ids"]:
                if artifact_id not in artifact_by_id:
                    raise EvidenceError(f"missing evaluation artifact record: {artifact_id}")
        return {
            "schema_version": 1,
            "run": run,
            "checkpoint": checkpoint,
            "model": model,
            "evaluations": evaluations,
            "artifacts": artifact_records,
            "limitations": limitations,
        }
