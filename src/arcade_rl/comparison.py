"""Registry-backed comparisons for completed checkpoint evaluations.

Comparisons in ArcadeRL Studio are deliberately descriptive.  A comparison
is only allowed to calculate deltas when both records use the same evaluation
protocol (including the ordered episode seed sequence).  The raw episode
records and their registry provenance remain in the response so a dashboard
or report never has to re-enter experiment values by hand.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .registry import RegistryError, validate_id, validate_sha256


class ComparisonError(RegistryError):
    """Raised when an evaluation cannot participate in a comparison."""


class ComparisonNotFound(ComparisonError):
    """Raised when one of the explicitly requested evaluation IDs is unknown."""


_ACCEPTED_STATUSES = frozenset({"completed", "imported"})


def _canonical(value: Any) -> str:
    """Serialize protocol values deterministically and fail closed on JSON issues."""

    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ComparisonError("comparison protocol contains non-JSON values") from exc


def _finite_float(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ComparisonError(f"{field} must be finite")
    return result


def _record(registry: Any, method_name: str, identifier: str, *, entity: str) -> dict[str, Any]:
    method = getattr(registry, method_name, None)
    if not callable(method):
        raise ComparisonError(f"registry cannot resolve {entity} records")
    value = method(identifier)
    if value is None:
        raise ComparisonNotFound(f"unknown {entity}: {identifier}")
    if not isinstance(value, Mapping):
        raise ComparisonError(f"registry returned an invalid {entity} record")
    return dict(value)


def _episode_records(
    evaluation: Mapping[str, Any],
) -> tuple[list[int], list[dict[str, Any]]]:
    raw_seeds = evaluation.get("episode_seeds")
    raw_episodes = evaluation.get("episodes")
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ComparisonError("evaluation requires explicit episode_seeds")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in raw_seeds):
        raise ComparisonError("evaluation episode_seeds must contain integers")
    if len(set(raw_seeds)) != len(raw_seeds):
        raise ComparisonError("evaluation episode_seeds must be unique")
    if not isinstance(raw_episodes, list) or len(raw_episodes) != len(raw_seeds):
        raise ComparisonError("evaluation raw episodes do not reconcile with episode_seeds")

    normalized: list[dict[str, Any]] = []
    for expected_episode, (raw_episode, expected_seed) in enumerate(
        zip(raw_episodes, raw_seeds, strict=True), start=1
    ):
        if not isinstance(raw_episode, Mapping):
            raise ComparisonError("evaluation raw episodes must be objects")
        episode = raw_episode.get("episode")
        seed = raw_episode.get("seed")
        if episode != expected_episode or seed != expected_seed:
            raise ComparisonError("evaluation episode order or seed does not match episode_seeds")
        reward = _finite_float(raw_episode.get("reward"), field="episode.reward")
        normalized.append({str(key): value for key, value in raw_episode.items()})
        normalized[-1]["reward"] = reward
    return list(raw_seeds), normalized


def _side(registry: Any, evaluation_id: str) -> dict[str, Any]:
    evaluation_id = validate_id(evaluation_id, field="evaluation_id")
    evaluation = _record(registry, "get_evaluation", evaluation_id, entity="evaluation")
    status = evaluation.get("status")
    if status not in _ACCEPTED_STATUSES:
        raise ComparisonError("comparisons require completed or imported evaluations")
    if evaluation.get("policy") != "checkpoint":
        raise ComparisonError("comparisons require checkpoint-policy evaluations")
    epsilon = _finite_float(evaluation.get("epsilon"), field="evaluation.epsilon")
    if epsilon != 0.0:
        raise ComparisonError("checkpoint comparisons require epsilon=0")

    checkpoint_id = evaluation.get("checkpoint_id")
    if not isinstance(checkpoint_id, str):
        raise ComparisonError("checkpoint evaluation requires checkpoint_id")
    checkpoint_id = validate_id(checkpoint_id, field="checkpoint_id")
    checkpoint = _record(registry, "get_checkpoint", checkpoint_id, entity="checkpoint")
    if checkpoint.get("status") not in _ACCEPTED_STATUSES:
        raise ComparisonError("comparisons require completed or imported checkpoints")

    run_id = evaluation.get("run_id")
    if not isinstance(run_id, str):
        raise ComparisonError("evaluation requires run_id provenance")
    run_id = validate_id(run_id, field="run_id")
    run = _record(registry, "get_run", run_id, entity="run")
    if run.get("status") not in _ACCEPTED_STATUSES:
        raise ComparisonError("comparisons require completed or imported evaluation runs")
    checkpoint_run_id = checkpoint.get("run_id")
    if not isinstance(checkpoint_run_id, str):
        raise ComparisonError("checkpoint requires run provenance")
    checkpoint_run_id = validate_id(checkpoint_run_id, field="checkpoint.run_id")
    training_run = _record(registry, "get_run", checkpoint_run_id, entity="checkpoint run")
    if checkpoint_run_id != run_id:
        spec = run.get("spec") if isinstance(run.get("spec"), Mapping) else {}
        if (
            spec.get("profile") != "checkpoint_evaluate"
            or spec.get("target_checkpoint_id") != checkpoint_id
            or spec.get("target_run_id") != checkpoint_run_id
        ):
            raise ComparisonError("cross-run evaluation does not name its checkpoint target")

    artifact_ids = evaluation.get("artifact_ids")
    if not isinstance(artifact_ids, list) or len(artifact_ids) != 1:
        raise ComparisonError("comparison evaluation requires one immutable JSON artifact")
    artifact = _record(
        registry,
        "get_artifact",
        validate_id(artifact_ids[0], field="artifact_id"),
        entity="evaluation artifact",
    )
    if (
        artifact.get("evaluation_id") != evaluation_id
        or artifact.get("run_id") != run_id
        or artifact.get("checkpoint_id") != checkpoint_id
        or artifact.get("status") not in _ACCEPTED_STATUSES
        or artifact.get("immutable") is not True
        or artifact.get("kind") != "json"
        or artifact.get("role") != "evaluation"
    ):
        raise ComparisonError("evaluation artifact provenance is incomplete")
    try:
        artifact_sha256 = validate_sha256(
            artifact.get("sha256"), field="evaluation_artifact.sha256"
        )
    except RegistryError as exc:
        raise ComparisonError(str(exc)) from exc
    seeds, episodes = _episode_records(evaluation)

    # These are required protocol fields for a matched comparison.  Keep the
    # values in the side record even when one is missing so the mismatch is
    # explainable to a caller.
    config_digest = evaluation.get("config_digest")
    source_digest = evaluation.get("source_digest")
    if config_digest is not None:
        try:
            config_digest = validate_sha256(config_digest, field="evaluation.config_digest")
        except RegistryError as exc:
            raise ComparisonError(str(exc)) from exc
    if source_digest is not None:
        try:
            source_digest = validate_sha256(source_digest, field="evaluation.source_digest")
        except RegistryError as exc:
            raise ComparisonError(str(exc)) from exc
    environment = evaluation.get("env_id")
    reward_semantics = evaluation.get("reward_semantics")
    if not isinstance(environment, str) or not environment:
        environment = None
    if reward_semantics is not None and not isinstance(reward_semantics, Mapping):
        raise ComparisonError("evaluation reward_semantics must be an object")
    aggregate = evaluation.get("aggregate")
    if not isinstance(aggregate, Mapping):
        raise ComparisonError("evaluation aggregate must be an object")
    _finite_float(aggregate.get("mean_reward"), field="evaluation.aggregate.mean_reward")

    return {
        "evaluation_id": evaluation_id,
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "status": status,
        "checkpoint_status": checkpoint.get("status"),
        "run_status": run.get("status"),
        "checkpoint_run_id": checkpoint_run_id,
        "training_seed": training_run.get("seed"),
        "evaluation_seed": evaluation.get("seed"),
        "policy": evaluation.get("policy"),
        "epsilon": epsilon,
        "environment": environment,
        "config_digest": config_digest,
        "source_digest": source_digest,
        "reward_semantics": dict(reward_semantics)
        if isinstance(reward_semantics, Mapping)
        else None,
        "episode_seeds": seeds,
        "episodes": episodes,
        "aggregate": dict(aggregate),
        "device": evaluation.get("device"),
        "runtime": evaluation.get("runtime"),
        "artifact_id": artifact["artifact_id"],
        "artifact_sha256": artifact_sha256,
        "evaluation": evaluation,
        "checkpoint": checkpoint,
        "run": run,
        "training_run": training_run,
    }


def _protocol(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> tuple[bool, dict[str, Any], list[str], list[dict[str, Any]]]:
    values = {
        "environment": (left.get("environment"), right.get("environment")),
        "config_digest": (left.get("config_digest"), right.get("config_digest")),
        "source_digest": (left.get("source_digest"), right.get("source_digest")),
        "reward_semantics": (left.get("reward_semantics"), right.get("reward_semantics")),
        "ordered_episode_seeds": (left.get("episode_seeds"), right.get("episode_seeds")),
    }
    comparisons = {
        field: _canonical(left_value) == _canonical(right_value) and left_value is not None
        for field, (left_value, right_value) in values.items()
    }
    mismatches = [field for field, matched in comparisons.items() if not matched]
    differences = [
        {"field": field, "left": values[field][0], "right": values[field][1]}
        for field in mismatches
    ]
    return (
        not mismatches,
        {"matched": not mismatches, "fields": comparisons, "mismatches": mismatches},
        mismatches,
        differences,
    )


def _warnings(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    if left.get("device") != right.get("device"):
        warnings.append(
            f"device differs: left={left.get('device')!r}, right={right.get('device')!r}"
        )
    if _canonical(left.get("runtime")) != _canonical(right.get("runtime")):
        warnings.append("runtime metadata differs; compare as descriptive local evidence")
    if (
        left.get("status") != right.get("status")
        or left.get("checkpoint_status") != right.get("checkpoint_status")
        or left.get("run_status") != right.get("run_status")
    ):
        warnings.append("import/completion status differs between the records")
    left_count = len(left["episodes"])
    right_count = len(right["episodes"])
    if left_count < 10 or right_count < 10:
        warnings.append(
            f"low sample count: left={left_count}, right={right_count}; "
            "observed means are descriptive"
        )
    warnings.append(
        "population SD (ddof=0) is reported; this comparison does not estimate "
        "inferential uncertainty"
    )
    return warnings


def _descriptive_side(side: Mapping[str, Any]) -> dict[str, Any]:
    """Return an explicit side-by-side record with no manually selected values."""

    return {
        key: side[key]
        for key in (
            "evaluation_id",
            "run_id",
            "checkpoint_id",
            "status",
            "checkpoint_status",
            "run_status",
            "checkpoint_run_id",
            "training_seed",
            "evaluation_seed",
            "policy",
            "epsilon",
            "environment",
            "config_digest",
            "source_digest",
            "reward_semantics",
            "episode_seeds",
            "episodes",
            "aggregate",
            "device",
            "runtime",
            "artifact_id",
            "artifact_sha256",
            "evaluation",
            "checkpoint",
            "run",
            "training_run",
        )
    }


def compare_checkpoint_evaluations(
    registry: Any,
    left_evaluation_id: str,
    right_evaluation_id: str,
) -> dict[str, Any]:
    """Compare two explicit checkpoint evaluations from a registry.

    A protocol mismatch is a successful descriptive response with
    ``matched=False`` and no delta fields.  Invalid/incomplete records raise
    ``ComparisonError`` so callers cannot accidentally present partial data as
    a valid comparison.
    """

    left_id = validate_id(left_evaluation_id, field="left_evaluation_id")
    right_id = validate_id(right_evaluation_id, field="right_evaluation_id")
    if left_id == right_id:
        raise ComparisonError("left and right evaluation IDs must be distinct")
    left = _side(registry, left_id)
    right = _side(registry, right_id)
    matched, protocol, mismatches, differences = _protocol(left, right)
    warnings = _warnings(left, right)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "kind": "checkpoint_comparison",
        "matched": matched,
        "status": "matched" if matched else "mismatched",
        "protocol": protocol,
        "left": _descriptive_side(left),
        "right": _descriptive_side(right),
        "warnings": warnings,
        "caveats": [
            "This is a descriptive comparison of registered raw episode records.",
            "Population SD uses ddof=0 and should be read with the displayed sample count.",
        ],
    }
    if not matched:
        payload["mismatches"] = mismatches
        payload["differences"] = differences
        return payload

    left_episodes: Sequence[Mapping[str, Any]] = left["episodes"]
    right_episodes: Sequence[Mapping[str, Any]] = right["episodes"]
    per_seed: list[dict[str, Any]] = []
    for seed, left_episode, right_episode in zip(
        left["episode_seeds"], left_episodes, right_episodes, strict=True
    ):
        left_reward = _finite_float(left_episode.get("reward"), field="left.episode.reward")
        right_reward = _finite_float(right_episode.get("reward"), field="right.episode.reward")
        per_seed.append(
            {
                "seed": seed,
                "left_reward": left_reward,
                "right_reward": right_reward,
                "delta_reward": right_reward - left_reward,
            }
        )
    left_mean = _finite_float(
        left["aggregate"].get("mean_reward"), field="left.aggregate.mean_reward"
    )
    right_mean = _finite_float(
        right["aggregate"].get("mean_reward"), field="right.aggregate.mean_reward"
    )
    payload["delta"] = {
        "mean_reward": right_mean - left_mean,
        "per_seed_reward": per_seed,
    }
    payload["per_seed"] = [
        {
            "seed": item["seed"],
            "left_reward": item["left_reward"],
            "right_reward": item["right_reward"],
            "delta": item["delta_reward"],
        }
        for item in per_seed
    ]
    return payload


# The descriptive name reads naturally in callers and keeps a stable seam for
# future comparison kinds without duplicating implementation.
build_checkpoint_comparison = compare_checkpoint_evaluations


__all__ = [
    "ComparisonError",
    "ComparisonNotFound",
    "build_checkpoint_comparison",
    "compare_checkpoint_evaluations",
]
