from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from arcade_rl.registry import Registry, RegistryError, json_digest, sha256_file

SOURCE_DIGEST = "a" * 64


def _config(*, total_steps: int = 3) -> dict[str, object]:
    return {
        "environment": {"env_id": "Fixture-v0"},
        "training": {"seed": 7, "total_steps": total_steps},
        "evaluation": {"episodes": 2, "epsilon": 0.0, "seed": 1000},
    }


def _create_run(registry: Registry, config: dict[str, object]) -> str:
    config_digest = json_digest(config)
    runtime = {"python": "3.13", "device": "cpu"}
    registry.create_run(
        {
            "run_id": "validation-run",
            "algorithm": "fixture-dqn",
            "env_id": "Fixture-v0",
            "seed": 7,
            "device": "cpu",
            "spec": config,
            "config_digest": config_digest,
            "source_digest": SOURCE_DIGEST,
            "runtime_digest": json_digest(runtime),
            "runtime": runtime,
            "command": "fixture validation",
        }
    )
    return config_digest


def _write_torch_checkpoint(
    path: Path,
    *,
    config: dict[str, object],
    step: int = 3,
    status: str = "complete",
) -> None:
    torch.save(
        {
            "step": step,
            "config": config,
            "online_state_dict": {},
            "target_state_dict": {},
            "optimizer_state_dict": {},
            "rng_state": {},
            "extra": {
                "status": status,
                "configured_total_steps": config["training"]["total_steps"],  # type: ignore[index]
                "target_steps": step,
            },
        },
        path,
    )


def _checkpoint_record(
    path: Path,
    config_digest: str,
    *,
    checkpoint_id: str = "validation-checkpoint",
    step: int = 3,
    status: str = "completed",
    training_complete: bool = True,
) -> dict[str, object]:
    return {
        "checkpoint_id": checkpoint_id,
        "run_id": "validation-run",
        "status": status,
        "step": step,
        "training_complete": training_complete,
        "path": path.name,
        "available": True,
        "sha256": sha256_file(path),
        "config_digest": config_digest,
        "source_digest": SOURCE_DIGEST,
        "format": "torch",
        "metadata": {"trusted_local_artifact": True},
    }


def _episodes() -> list[dict[str, object]]:
    return [
        {
            "episode": 1,
            "seed": 1000,
            "reward": 1.0,
            "length": 10,
            "terminated": True,
            "truncated": False,
        },
        {
            "episode": 2,
            "seed": 1001,
            "reward": -1.0,
            "length": 14,
            "terminated": True,
            "truncated": False,
        },
    ]


def _aggregate() -> dict[str, float | int]:
    return {
        "episodes": 2,
        "mean_reward": 0.0,
        "std_reward": 1.0,
        "std_reward_population": 1.0,
        "min_reward": -1.0,
        "max_reward": 1.0,
        "mean_length": 12.0,
        "std_length": 2.0,
        "std_length_population": 2.0,
        "total_reward": 0.0,
        "terminated_count": 2,
        "truncated_count": 0,
        "terminated_rate": 1.0,
        "truncated_rate": 0.0,
    }


def _evaluation_record(config_digest: str) -> dict[str, object]:
    return {
        "evaluation_id": "validation-evaluation",
        "run_id": "validation-run",
        "checkpoint_id": "validation-checkpoint",
        "status": "completed",
        "policy": "checkpoint",
        "env_id": "Fixture-v0",
        "config_digest": config_digest,
        "source_digest": SOURCE_DIGEST,
        "seed": 1000,
        "episode_seeds": [1000, 1001],
        "episodes": _episodes(),
        "episodes_requested": 2,
        "episodes_completed": 2,
        "epsilon": 0.0,
        "device": "cpu",
        "aggregate": _aggregate(),
        "reward_semantics": {"evaluation_reward_clipped": False},
        "runtime": {"python": "3.13"},
        "command": "fixture evaluation",
    }


def _registry_with_checkpoint(tmp_path: Path) -> tuple[Registry, str, Path]:
    config = _config()
    registry = Registry(tmp_path / "registry.sqlite3", project_root=tmp_path)
    config_digest = _create_run(registry, config)
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_torch_checkpoint(checkpoint_path, config=config)
    registry.create_checkpoint(_checkpoint_record(checkpoint_path, config_digest))
    return registry, config_digest, checkpoint_path


def test_available_trusted_checkpoint_and_imported_unavailable_record(tmp_path: Path) -> None:
    config = _config()
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_torch_checkpoint(checkpoint_path, config=config)
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        config_digest = _create_run(registry, config)
        checkpoint = registry.create_checkpoint(_checkpoint_record(checkpoint_path, config_digest))
        assert checkpoint["bytes"] == checkpoint_path.stat().st_size
        assert checkpoint["training_complete"] is True

        imported = registry.create_checkpoint(
            {
                "checkpoint_id": "imported-checkpoint",
                "run_id": "validation-run",
                "status": "imported",
                "step": 1_000_000,
                "training_complete": True,
                "path": None,
                "available": False,
                "sha256": "b" * 64,
                "bytes": None,
                "config_digest": config_digest,
                "source_digest": SOURCE_DIGEST,
                "format": "torch",
                "metadata": {"checkpoint_bytes_copied": False},
            }
        )
        assert imported["available"] is False
        assert imported["path"] is None


def test_available_checkpoint_rejects_hash_bytes_and_symlink_escape(tmp_path: Path) -> None:
    config = _config()
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_torch_checkpoint(checkpoint_path, config=config)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.pt"
    _write_torch_checkpoint(outside, config=config)
    symlink = tmp_path / "escape.pt"
    symlink.symlink_to(outside)
    try:
        with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
            config_digest = _create_run(registry, config)
            bad_hash = _checkpoint_record(checkpoint_path, config_digest)
            bad_hash["sha256"] = "f" * 64
            with pytest.raises(RegistryError, match="SHA-256"):
                registry.create_checkpoint(bad_hash)

            bad_bytes = _checkpoint_record(
                checkpoint_path, config_digest, checkpoint_id="bytes-checkpoint"
            )
            bad_bytes["bytes"] = checkpoint_path.stat().st_size + 1
            with pytest.raises(RegistryError, match="byte count"):
                registry.create_checkpoint(bad_bytes)

            escaped = _checkpoint_record(symlink, config_digest, checkpoint_id="escaped-checkpoint")
            with pytest.raises(RegistryError, match="outside the project root"):
                registry.create_checkpoint(escaped)
    finally:
        outside.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("embedded_config", "embedded_step", "embedded_status", "record_updates", "message"),
    [
        (_config(total_steps=4), 3, "complete", {}, "config digest"),
        (_config(), 2, "complete", {}, "embedded step"),
        (
            _config(),
            2,
            "bounded_stop",
            {"step": 2, "training_complete": True},
            "training_complete",
        ),
        (_config(), 3, "running", {}, "embedded status"),
    ],
)
def test_trusted_torch_checkpoint_envelope_must_agree(
    tmp_path: Path,
    embedded_config: dict[str, object],
    embedded_step: int,
    embedded_status: str,
    record_updates: dict[str, object],
    message: str,
) -> None:
    run_config = _config()
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_torch_checkpoint(
        checkpoint_path,
        config=embedded_config,
        step=embedded_step,
        status=embedded_status,
    )
    with Registry(tmp_path / "registry.sqlite3", project_root=tmp_path) as registry:
        config_digest = _create_run(registry, run_config)
        record = _checkpoint_record(checkpoint_path, config_digest)
        record.update(record_updates)
        with pytest.raises(RegistryError, match=message):
            registry.create_checkpoint(record)


def test_evaluation_recomputes_population_statistics_and_boundaries(tmp_path: Path) -> None:
    registry, config_digest, _checkpoint_path = _registry_with_checkpoint(tmp_path)
    with registry:
        evaluation = registry.create_evaluation(_evaluation_record(config_digest))
        assert evaluation["aggregate"]["std_reward_population"] == 1.0
        assert evaluation["aggregate"]["terminated_count"] == 2
        assert evaluation["episode_seeds"] == [1000, 1001]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value["episodes"][0].update(seed=999), "episode seed"),
        (lambda value: value["episodes"][0].update(reward=float("nan")), "finite"),
        (lambda value: value["episodes"][0].update(terminated=False), "terminal boundary"),
        (lambda value: value["aggregate"].update(std_reward=0.5), "aggregate mismatch"),
        (lambda value: value.update(episodes_requested=3), "partial or truncated"),
        (lambda value: value["episodes"][0].update(note="unexpected"), "unknown"),
    ],
)
def test_evaluation_negative_evidence_fails_closed(
    tmp_path: Path, mutation: object, message: str
) -> None:
    registry, config_digest, _checkpoint_path = _registry_with_checkpoint(tmp_path)
    with registry:
        record = deepcopy(_evaluation_record(config_digest))
        mutation(record)  # type: ignore[operator]
        with pytest.raises(RegistryError, match=message):
            registry.create_evaluation(record)


def test_evaluation_rechecks_checkpoint_hash_and_config(tmp_path: Path) -> None:
    registry, config_digest, checkpoint_path = _registry_with_checkpoint(tmp_path)
    with registry:
        checkpoint_path.write_bytes(b"tampered after registration")
        with pytest.raises(RegistryError, match="SHA-256"):
            registry.create_evaluation(_evaluation_record(config_digest))

    clean_root = tmp_path / "clean"
    clean_root.mkdir()
    registry, config_digest, _checkpoint_path = _registry_with_checkpoint(clean_root)
    with registry:
        record = _evaluation_record(config_digest)
        record["config_digest"] = "c" * 64
        with pytest.raises(RegistryError, match="config digest"):
            registry.create_evaluation(record)
