"""Subprocess entry point for the closed local ArcadeRL job profiles."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .evaluation import evaluate_checkpoint, evaluate_random
from .jobs import (
    ALLOWED_PROFILES,
    PROFILE_SPECS,
    _relative_path,
    _sha256,
    atomic_write_json,
    read_json,
    validate_checkpoint_id,
    validate_run_id,
)
from .playback import capture_checkpoint_playback
from .preflight import run_preflight
from .protocols import CHECKPOINT_EVALUATION_PROTOCOL
from .training import train


def _open_existing_registry(root: Path) -> Any:
    """Open the one project registry, refusing to create a new one in a worker."""

    from .registry import Registry

    registry_path = root / "data" / "arcade_rl.sqlite3"
    if not registry_path.is_file():
        raise FileNotFoundError(
            "checkpoint_evaluate requires the existing registry at "
            f"{_relative_path(registry_path, root)}"
        )
    return Registry(registry_path, project_root=root)


def _resolve_registered_checkpoint(
    root: Path,
    checkpoint_id: str,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve checkpoint, model, target run, and config exclusively via Registry."""

    from .config import load_config
    from .registry import json_digest, safe_relative_path

    checkpoint_id = validate_checkpoint_id(checkpoint_id)
    registry = _open_existing_registry(root)
    try:
        checkpoint = registry.get_checkpoint(checkpoint_id)
        if not isinstance(checkpoint, dict):
            raise ValueError(f"registered checkpoint not found: {checkpoint_id}")
        if checkpoint.get("status") not in {"completed", "imported"}:
            raise ValueError("checkpoint_evaluate requires a completed or imported checkpoint")
        if checkpoint.get("available") is not True:
            raise ValueError("checkpoint_evaluate requires an available checkpoint")
        raw_checkpoint_path = checkpoint.get("path")
        if not isinstance(raw_checkpoint_path, str):
            raise ValueError("available checkpoint record requires a relative path")
        checkpoint_relative = safe_relative_path(raw_checkpoint_path, field="checkpoint.path")
        checkpoint_path = (root / checkpoint_relative).resolve()
        try:
            checkpoint_path.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError("registered checkpoint path resolves outside project root") from exc
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"registered checkpoint file is unavailable: {checkpoint_relative}"
            )
        checkpoint_sha = str(checkpoint.get("sha256", ""))
        if not checkpoint_sha or _sha256(checkpoint_path) != checkpoint_sha:
            raise ValueError("registered checkpoint SHA-256 does not match file bytes")
        checkpoint_bytes = checkpoint.get("bytes")
        if checkpoint_bytes is not None and int(checkpoint_bytes) != checkpoint_path.stat().st_size:
            raise ValueError("registered checkpoint byte count does not match file")

        target_run_id = checkpoint.get("run_id")
        if not isinstance(target_run_id, str):
            raise ValueError("registered checkpoint is missing target run provenance")
        target_run = registry.get_run(target_run_id)
        if not isinstance(target_run, dict):
            raise ValueError(f"registered checkpoint target run not found: {target_run_id}")
        models = registry.list_models(target_run_id)
        matching_models = [
            item
            for item in models
            if isinstance(item, dict) and item.get("checkpoint_id") == checkpoint_id
        ]
        if len(matching_models) != 1:
            raise ValueError("checkpoint_evaluate requires exactly one registered model")
        model = matching_models[0]
        if model.get("status") not in {"completed", "imported"}:
            raise ValueError("checkpoint_evaluate requires a completed or imported model")
        if model.get("path") is not None and model.get("path") != checkpoint_relative:
            raise ValueError("registered model path does not match checkpoint path")
        if model.get("sha256") is not None and model.get("sha256") != checkpoint_sha:
            raise ValueError("registered model SHA-256 does not match checkpoint")

        target_spec = target_run.get("spec")
        config_value = target_spec.get("config") if isinstance(target_spec, dict) else None
        if not isinstance(config_value, str):
            raise ValueError("registered checkpoint target run is missing a config path")
        config_relative = safe_relative_path(config_value, field="run.spec.config")
        config_path = (root / config_relative).resolve()
        try:
            config_path.relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError("registered config path resolves outside project root") from exc
        if not config_path.is_file():
            raise FileNotFoundError(f"registered config file is unavailable: {config_relative}")
        config = load_config(config_path).to_dict()
        config_digest = json_digest(config)
        if checkpoint.get("config_digest") != config_digest:
            raise ValueError("registered checkpoint config digest does not match config file")
        if target_run.get("config_digest") not in {None, config_digest}:
            raise ValueError("registered target run config digest does not match config file")
        return checkpoint_path, config_path, checkpoint, model, target_run
    finally:
        registry.close()


def _as_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "to_dict"):
        result = value.to_dict()
    elif isinstance(value, dict):
        result = dict(value)
    else:
        raise TypeError(
            f"profile result must be a mapping or expose to_dict(), got {type(value)!r}"
        )
    if not isinstance(result, dict):
        raise TypeError("profile result to_dict() must return a mapping")
    return result


def _portable_result(value: Any, root: Path) -> Any:
    """Make engine result paths stable relative to the project root."""

    if isinstance(value, dict):
        return {str(key): _portable_result(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_result(item, root) for item in value]
    if isinstance(value, tuple):
        return [_portable_result(item, root) for item in value]
    if isinstance(value, Path):
        return _relative_path(value, root)
    return value


def _artifact(path: Path, root: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"expected profile artifact was not created: {path}")
    return {
        "path": _relative_path(path, root),
        "sha256": _sha256(path),
    }


def _write_profile_json(path: Path, payload: dict[str, Any]) -> Path:
    return atomic_write_json(path, payload)


def _publish_checkpoint(source: Path, destination: Path) -> Path:
    """Atomically promote a run checkpoint into its immutable model directory."""

    if destination.exists():
        raise FileExistsError(f"model checkpoint already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, destination)
    return destination


def _execute_registered_checkpoint_evaluation(
    *,
    profile: str,
    run_id: str,
    checkpoint_id: str,
    project_root: Path,
    artifact_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Evaluate one registry checkpoint under the fixed ten-seed protocol."""

    spec = PROFILE_SPECS[profile]
    if spec.protocol != CHECKPOINT_EVALUATION_PROTOCOL or spec.device != "cpu":
        raise ValueError("checkpoint_evaluate profile has an invalid fixed protocol")
    if spec.episode_seeds != tuple(range(1000, 1010)):
        raise ValueError("checkpoint_evaluate profile must use seeds 1000 through 1009")

    checkpoint_path, config_path, checkpoint, model, target_run = _resolve_registered_checkpoint(
        project_root, checkpoint_id
    )
    evaluation_result = evaluate_checkpoint(
        config_path,
        checkpoint_path,
        episode_seeds=spec.episode_seeds,
        device="cpu",
    )
    evaluation_payload = _portable_result(_as_dict(evaluation_result), project_root)
    if not isinstance(evaluation_payload, dict):  # defensive; _as_dict guarantees this
        raise TypeError("registered checkpoint evaluation must produce an object")
    if evaluation_payload.get("checkpoint_sha256") != checkpoint.get("sha256"):
        raise ValueError("evaluation checkpoint SHA-256 does not match registered checkpoint")
    if evaluation_payload.get("episode_seeds") != list(spec.episode_seeds):
        raise ValueError("evaluation episode seeds do not match checkpoint_evaluate protocol")
    episodes = evaluation_payload.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != len(spec.episode_seeds):
        raise ValueError("checkpoint_evaluate did not complete all ten protocol episodes")
    if any(
        not isinstance(item, dict) or item.get("seed") != spec.episode_seeds[index]
        for index, item in enumerate(episodes)
    ):
        raise ValueError("checkpoint_evaluate raw episode seeds are not explicit and ordered")

    evaluation_id = f"{run_id}-evaluation"
    evaluation_payload.update(
        {
            "evaluation_id": evaluation_id,
            "checkpoint_id": checkpoint_id,
            "model_id": model.get("model_id"),
            "source_run_id": target_run.get("run_id"),
            "protocol": spec.protocol,
            "epsilon": 0.0,
            "device": "cpu",
            "local_only": True,
            "config_path": _relative_path(config_path, project_root),
        }
    )
    output_path = _write_profile_json(artifact_dir / "evaluation.json", evaluation_payload)
    artifacts = {"evaluation": _artifact(output_path, project_root)}
    return evaluation_payload, artifacts


def execute_profile(
    profile: str,
    *,
    run_id: str,
    project_root: str | Path,
    run_dir: str | Path,
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Run one allowlisted profile using the real engine functions."""

    validate_run_id(run_id)
    if profile not in ALLOWED_PROFILES or profile not in PROFILE_SPECS:
        raise ValueError(f"profile is not allowlisted: {profile!r}")
    root = Path(project_root).resolve()
    job_dir = Path(run_dir).resolve()
    spec = PROFILE_SPECS[profile]
    if spec.protocol is None and checkpoint_id is not None:
        raise ValueError("checkpoint_id is only accepted for checkpoint_evaluate")
    if spec.protocol is not None:
        if checkpoint_id is None:
            raise ValueError("checkpoint_id is required for checkpoint_evaluate")
        checkpoint_id = validate_checkpoint_id(checkpoint_id)
    config_path = (root / spec.config).resolve()
    if spec.protocol is None and not config_path.is_file():
        raise FileNotFoundError(f"profile configuration is missing: {config_path}")
    if root not in job_dir.parents:
        raise ValueError("run_dir must be inside the project root")
    artifact_dir = root / "data" / "runs" / run_id
    model_dir = root / "data" / "models" / f"{run_id}-model"
    if artifact_dir.exists() or (spec.protocol is None and model_dir.exists()):
        raise FileExistsError(f"runtime artifacts already exist for {run_id}")
    artifact_dir.mkdir(parents=True)

    artifacts: dict[str, dict[str, str]] = {}
    payload: dict[str, Any] = {
        "run_id": run_id,
        "profile": profile,
        "local_only": True,
        "config_path": _relative_path(config_path, root),
    }

    if profile == "checkpoint_evaluate":
        assert checkpoint_id is not None  # validated above
        evaluation_payload, evaluation_artifacts = _execute_registered_checkpoint_evaluation(
            profile=profile,
            run_id=run_id,
            checkpoint_id=checkpoint_id,
            project_root=root,
            artifact_dir=artifact_dir,
        )
        payload["config_path"] = evaluation_payload["config_path"]
        payload["checkpoint_id"] = checkpoint_id
        payload["evaluation"] = evaluation_payload
        payload["artifacts"] = evaluation_artifacts
        payload["protocol"] = spec.protocol
        payload["model_id"] = evaluation_payload.get("model_id")
        payload["source_run_id"] = evaluation_payload.get("source_run_id")
        return payload
    if profile == "preflight":
        preflight_result = _portable_result(run_preflight(config_path), root)
        output_path = _write_profile_json(artifact_dir / "preflight.json", preflight_result)
        payload["preflight"] = preflight_result
        artifacts["preflight"] = _artifact(output_path, root)
    elif profile == "random_evaluate":
        evaluation_result = _portable_result(
            _as_dict(evaluate_random(config_path, episodes=spec.episodes or 1, seed=1000)), root
        )
        output_path = _write_profile_json(artifact_dir / "evaluation.json", evaluation_result)
        payload["evaluation"] = evaluation_result
        artifacts["evaluation"] = _artifact(output_path, root)
    elif profile == "smoke_train":
        training_dir = artifact_dir / "training"
        training_result = train(
            config_path,
            training_dir,
            device=spec.device,
            max_steps=spec.max_steps,
        )
        training_payload = _portable_result(_as_dict(training_result), root)
        checkpoint_path = _publish_checkpoint(
            training_result.checkpoint_path,
            model_dir / "checkpoint.pt",
        )
        training_payload["checkpoint_path"] = _relative_path(checkpoint_path, root)
        output_path = _write_profile_json(artifact_dir / "training.json", training_payload)
        payload["training"] = training_payload
        artifacts["training_result"] = _artifact(output_path, root)
        artifacts["checkpoint"] = _artifact(checkpoint_path, root)
        artifacts["metrics"] = _artifact(training_result.metrics_path, root)
    else:
        # This is intentionally a real train -> checkpoint -> greedy-eval path.
        training_dir = artifact_dir / "training"
        training_result = train(
            config_path,
            training_dir,
            device=spec.device,
            max_steps=spec.max_steps,
        )
        training_payload = _portable_result(_as_dict(training_result), root)
        checkpoint_path = _publish_checkpoint(
            training_result.checkpoint_path,
            model_dir / "checkpoint.pt",
        )
        training_payload["checkpoint_path"] = _relative_path(checkpoint_path, root)
        training_output = _write_profile_json(artifact_dir / "training.json", training_payload)
        if training_result.status not in {"bounded_stop", "complete"}:
            raise RuntimeError(
                f"{profile} requires a completed or bounded training checkpoint; "
                f"received status {training_result.status!r}"
            )
        evaluation_result = evaluate_checkpoint(
            config_path,
            checkpoint_path,
            episodes=spec.episodes or 1,
            seed=1000,
            device=spec.device,
        )
        evaluation_payload = _portable_result(_as_dict(evaluation_result), root)
        evaluation_output = _write_profile_json(
            artifact_dir / "evaluation.json", evaluation_payload
        )
        playback_dir = artifact_dir / "playback"
        playback_manifest = capture_checkpoint_playback(
            config_path,
            checkpoint_path,
            playback_dir,
            seed=1000,
            max_frames=24,
            device=spec.device,
        )
        playback_payload = {
            **playback_manifest,
            "frames": [
                {
                    **frame,
                    "path": _relative_path(playback_dir / str(frame["path"]), root),
                }
                for frame in playback_manifest["frames"]
            ],
        }
        payload["training"] = training_payload
        payload["evaluation"] = evaluation_payload
        payload["playback"] = playback_payload
        artifacts["training_result"] = _artifact(training_output, root)
        artifacts["evaluation"] = _artifact(evaluation_output, root)
        artifacts["checkpoint"] = _artifact(checkpoint_path, root)
        artifacts["metrics"] = _artifact(training_result.metrics_path, root)
        artifacts["playback_manifest"] = _artifact(playback_dir / "manifest.json", root)

    payload["artifacts"] = artifacts
    return payload


def _update_state(state_path: Path, **updates: Any) -> None:
    try:
        state = read_json(state_path)
    except FileNotFoundError:
        state = {}
    state.update(updates)
    atomic_write_json(state_path, state)


def _run(args: argparse.Namespace) -> int:
    run_id = validate_run_id(args.run_id)
    project_root = Path(args.project_root).resolve()
    run_dir = Path(args.run_dir).resolve()
    state_path = Path(args.state_file).resolve()
    result_path = Path(args.result_file).resolve()
    _update_state(state_path, status="running", pid=os.getpid())
    try:
        profile_payload = execute_profile(
            args.profile,
            run_id=run_id,
            project_root=project_root,
            run_dir=run_dir,
            checkpoint_id=getattr(args, "checkpoint_id", None),
        )
        result_payload = {
            **profile_payload,
            "status": "complete",
            "pid": os.getpid(),
        }
        atomic_write_json(result_path, result_payload)
        _update_state(
            state_path,
            status="complete",
            pid=os.getpid(),
            return_code=0,
            result_path=_relative_path(result_path, project_root),
        )
        print(json.dumps(result_payload, indent=2, sort_keys=True))
        return 0
    except BaseException as exc:  # worker must preserve honest failure evidence
        error_payload = {
            "run_id": run_id,
            "profile": args.profile,
            "status": "failed",
            "local_only": True,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
        atomic_write_json(result_path, error_payload)
        _update_state(
            state_path,
            status="failed",
            pid=os.getpid(),
            return_code=1,
            reason=f"{type(exc).__name__}: {exc}",
            result_path=_relative_path(result_path, project_root),
        )
        print(json.dumps(error_payload, indent=2, sort_keys=True))
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one ArcadeRL local worker profile")
    parser.add_argument("--profile", choices=sorted(ALLOWED_PROFILES), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--state-file", required=True, type=Path)
    parser.add_argument("--result-file", required=True, type=Path)
    parser.add_argument(
        "--checkpoint-id",
        default=None,
        help="registered checkpoint ID (required only for checkpoint_evaluate)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    return _run(build_parser().parse_args(argv))


if __name__ == "__main__":  # pragma: no cover - exercised by subprocess tests
    raise SystemExit(main())


__all__ = ["ALLOWED_PROFILES", "build_parser", "execute_profile", "main"]
