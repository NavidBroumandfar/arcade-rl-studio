from __future__ import annotations

from pathlib import Path

import pytest

from arcade_rl.comparison import ComparisonError, compare_checkpoint_evaluations
from arcade_rl.registry import Registry, json_digest, sha256_file

SOURCE_DIGEST = "a" * 64


def _protocol() -> tuple[dict[str, object], str]:
    config = {
        "environment": {"env_id": "Fixture-v0"},
        "evaluation": {"epsilon": 0.0, "seed": 1000, "episodes": 2},
    }
    return config, json_digest(config)


def _seeded_episodes(offset: float = 0.0) -> list[dict[str, object]]:
    return [
        {
            "episode": 1,
            "seed": 1000,
            "reward": 1.0 + offset,
            "length": 10,
            "terminated": True,
            "truncated": False,
        },
        {
            "episode": 2,
            "seed": 1001,
            "reward": -1.0 + offset,
            "length": 14,
            "terminated": True,
            "truncated": False,
        },
    ]


def _aggregate(episodes: list[dict[str, object]]) -> dict[str, float | int]:
    rewards = [float(item["reward"]) for item in episodes]
    return {
        "episodes": len(rewards),
        "mean_reward": sum(rewards) / len(rewards),
        "std_reward_population": 1.0,
    }


def _add_eval(
    registry: Registry,
    *,
    suffix: str,
    config_digest: str,
    source_digest: str | None = SOURCE_DIGEST,
    episode_seeds: list[int] | None = None,
    policy: str = "checkpoint",
    status: str = "imported",
    epsilon: float = 0.0,
    device: str = "cpu",
    runtime: dict[str, object] | None = None,
    offset: float = 0.0,
) -> str:
    run_id = f"run-comparison-{suffix}"
    checkpoint_id = f"checkpoint-comparison-{suffix}"
    evaluation_id = f"evaluation-comparison-{suffix}"
    artifact_id = f"artifact-comparison-{suffix}"
    registry.create_run(
        {
            "run_id": run_id,
            "algorithm": "fixture-dqn",
            "env_id": "Fixture-v0",
            "status": "imported",
            "seed": 7,
            "device": device,
            "spec": {"comparison": True},
            "config_digest": config_digest,
            "source_digest": source_digest,
            "runtime_digest": "b" * 64,
            "runtime": runtime or {"python": "3.13"},
            "command": "fixture comparison",
            "limitations": ["comparison fixture"],
        }
    )
    registry.create_checkpoint(
        {
            "checkpoint_id": checkpoint_id,
            "run_id": run_id,
            "status": status,
            "step": 3,
            "training_complete": True,
            "path": None,
            "available": False,
            "sha256": ("c" if suffix.startswith("left") else "d") * 64,
            "bytes": None,
            "config_digest": config_digest,
            "source_digest": source_digest,
            "format": "torch",
        }
    )
    episodes = _seeded_episodes(offset)
    seeds = episode_seeds or [1000, 1001]
    for episode, seed in zip(episodes, seeds, strict=True):
        episode["seed"] = seed
    registry.create_evaluation(
        {
            "evaluation_id": evaluation_id,
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "status": status,
            "policy": policy,
            "env_id": "Fixture-v0",
            "config_digest": config_digest,
            "source_digest": source_digest,
            "seed": seeds[0],
            "episode_seeds": seeds,
            "episodes": episodes,
            "episodes_requested": len(episodes),
            "episodes_completed": len(episodes),
            "epsilon": epsilon,
            "device": device,
            "aggregate": _aggregate(episodes),
            "reward_semantics": {"evaluation_reward_clipped": False},
            "runtime": runtime or {"python": "3.13"},
            "artifact_ids": [artifact_id],
        }
    )
    artifact_path = registry.project_root / f"{artifact_id}.json"
    artifact_path.write_text('{"fixture": true}\n', encoding="utf-8")
    registry.create_artifact(
        {
            "artifact_id": artifact_id,
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "evaluation_id": evaluation_id,
            "status": status,
            "kind": "json",
            "role": "evaluation",
            "path": artifact_path.relative_to(registry.project_root).as_posix(),
            "available": True,
            "sha256": sha256_file(artifact_path),
            "bytes": artifact_path.stat().st_size,
            "mime_type": "application/json",
            "immutable": True,
        }
    )
    return evaluation_id


@pytest.fixture()
def comparison_registry(tmp_path: Path) -> Registry:
    registry = Registry(tmp_path / "registry.sqlite3", project_root=tmp_path)
    config, config_digest = _protocol()
    del config
    _add_eval(registry, suffix="left", config_digest=config_digest, offset=0.0)
    _add_eval(registry, suffix="right", config_digest=config_digest, offset=2.0)
    yield registry
    registry.close()


def test_registry_checkpoint_filter_and_matched_raw_delta(
    comparison_registry: Registry,
) -> None:
    filtered = comparison_registry.list_evaluations(checkpoint_id="checkpoint-comparison-left")
    assert [item["evaluation_id"] for item in filtered] == ["evaluation-comparison-left"]

    result = compare_checkpoint_evaluations(
        comparison_registry,
        "evaluation-comparison-left",
        "evaluation-comparison-right",
    )
    assert result["matched"] is True
    assert result["delta"] == {
        "mean_reward": 2.0,
        "per_seed_reward": [
            {
                "seed": 1000,
                "left_reward": 1.0,
                "right_reward": 3.0,
                "delta_reward": 2.0,
            },
            {
                "seed": 1001,
                "left_reward": -1.0,
                "right_reward": 1.0,
                "delta_reward": 2.0,
            },
        ],
    }
    assert result["per_seed"][1] == {
        "seed": 1001,
        "left_reward": -1.0,
        "right_reward": 1.0,
        "delta": 2.0,
    }
    assert any("low sample count" in warning for warning in result["warnings"])
    assert any("population SD" in warning for warning in result["warnings"])
    assert not any(
        forbidden in result for forbidden in ("winner", "significance", "confidence", "superiority")
    )


def test_mismatched_protocol_is_descriptive_without_delta(
    comparison_registry: Registry,
) -> None:
    _, config_digest = _protocol()
    mismatch_id = _add_eval(
        comparison_registry,
        suffix="mismatch",
        config_digest=config_digest,
        episode_seeds=[1000, 1002],
    )
    result = compare_checkpoint_evaluations(
        comparison_registry,
        "evaluation-comparison-left",
        mismatch_id,
    )
    assert result["matched"] is False
    assert "ordered_episode_seeds" in result["mismatches"]
    assert result["differences"] == [
        {
            "field": "ordered_episode_seeds",
            "left": [1000, 1001],
            "right": [1000, 1002],
        }
    ]
    assert "delta" not in result
    assert result["left"]["episodes"]
    assert result["right"]["episodes"]


@pytest.mark.parametrize(
    "updates",
    [
        {"status": "running"},
        {"policy": "random"},
        {"epsilon": 0.1},
    ],
)
def test_comparison_rejects_non_checkpoint_policy_records(
    comparison_registry: Registry, updates: dict[str, object]
) -> None:
    # Registry records are immutable; use a tiny duck registry to exercise the
    # fail-closed service validation without weakening SQLite invariants.
    evaluation = comparison_registry.get_evaluation("evaluation-comparison-left")
    checkpoint = comparison_registry.get_checkpoint("checkpoint-comparison-left")
    run = comparison_registry.get_run("run-comparison-left")
    assert evaluation and checkpoint and run
    evaluation = {**evaluation, **updates}

    class Records:
        def get_evaluation(self, _identifier: str) -> dict[str, object]:
            return evaluation  # type: ignore[return-value]

        def get_checkpoint(self, _identifier: str) -> dict[str, object]:
            return checkpoint  # type: ignore[return-value]

        def get_run(self, _identifier: str) -> dict[str, object]:
            return run  # type: ignore[return-value]

    with pytest.raises(ComparisonError):
        compare_checkpoint_evaluations(
            Records(), "evaluation-comparison-left", "evaluation-comparison-right"
        )


def test_comparison_requires_distinct_explicit_ids(
    comparison_registry: Registry,
) -> None:
    with pytest.raises(ComparisonError, match="distinct"):
        compare_checkpoint_evaluations(
            comparison_registry,
            "evaluation-comparison-left",
            "evaluation-comparison-left",
        )
