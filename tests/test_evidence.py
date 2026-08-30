from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from arcade_rl.evidence import (
    EvidenceError,
    bootstrap_verified_evidence,
    load_evaluation,
    validate_metrics_jsonl,
)

ROOT = Path(__file__).parents[1]


def test_curated_evaluation_is_normalized_with_explicit_episode_seeds() -> None:
    result = load_evaluation(ROOT / "evidence/source/pong-dqn-1m-evaluation.json")
    assert result["policy"] == "checkpoint"
    assert result["episodes_requested"] == 10
    assert result["episode_seeds"] == list(range(1000, 1010))
    assert result["aggregate"]["mean_reward"] == pytest.approx(-5.2)
    assert result["aggregate"]["std_reward_population"] == pytest.approx(7.547184905645283)
    assert result["aggregate"]["terminated_count"] == 10
    assert result["aggregate"]["truncated_count"] == 0


def test_bootstrap_is_idempotent_and_does_not_copy_checkpoint(tmp_path: Path) -> None:
    database = tmp_path / "data" / "arcade_rl.sqlite3"
    first = bootstrap_verified_evidence(ROOT, registry_path=database)
    second = bootstrap_verified_evidence(ROOT, registry_path=database)
    assert first["run"]["run_id"] == "imported-pong-dqn-seed42-1m"
    assert second["run"]["run_id"] == first["run"]["run_id"]
    assert first["checkpoint"]["available"] is False
    assert first["checkpoint"]["path"] is None
    assert (
        first["checkpoint"]["sha256"]
        == "3247ed63667172d1aaecff7e5138a9df9d8b0f1e086ed41c29a6af0498c940a2"
    )
    assert len(first["evaluations"]) == 2
    assert len(first["artifacts"]) == 7
    assert len(second["evaluations"]) == 2
    assert not list(tmp_path.rglob("*.pt"))


def test_bootstrap_default_uses_canonical_registry_path(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "evidence", tmp_path / "evidence")

    bootstrap_verified_evidence(tmp_path)

    assert (tmp_path / "data" / "arcade_rl.sqlite3").is_file()
    assert not (tmp_path / "data" / "registry.sqlite3").exists()


def test_evaluation_unknown_field_and_aggregate_mismatch_fail_closed(tmp_path: Path) -> None:
    source = ROOT / "evidence/source/pong-dqn-1m-evaluation.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["unexpected"] = True
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvidenceError, match="unknown evaluation field"):
        load_evaluation(unknown)

    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["aggregate"]["mean_reward"] = -4.0
    mismatch = tmp_path / "mismatch.json"
    mismatch.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvidenceError, match="aggregate mismatch"):
        load_evaluation(mismatch)


def test_checkpoint_epsilon_and_episode_boundary_are_enforced(tmp_path: Path) -> None:
    payload = json.loads(
        (ROOT / "evidence/source/pong-dqn-1m-evaluation.json").read_text(encoding="utf-8")
    )
    payload["config"]["evaluation"]["epsilon"] = 0.1
    bad_epsilon = tmp_path / "bad-epsilon.json"
    bad_epsilon.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvidenceError, match="epsilon=0"):
        load_evaluation(bad_epsilon)

    payload = json.loads(
        (ROOT / "evidence/source/pong-dqn-1m-evaluation.json").read_text(encoding="utf-8")
    )
    payload["episodes"][0]["terminated"] = False
    bad_boundary = tmp_path / "bad-boundary.json"
    bad_boundary.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EvidenceError, match="exactly one"):
        load_evaluation(bad_boundary)


def test_metrics_validation_rejects_nonfinite_and_decreasing_steps(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        "\n".join(
            [
                json.dumps(
                    {"type": "update", "step": 1, "epsilon": 1.0, "loss": 0.5, "replay_size": 2}
                ),
                json.dumps(
                    {
                        "type": "episode",
                        "step": 2,
                        "episode": 1,
                        "reward": 1.0,
                        "length": 2,
                        "terminated": True,
                        "truncated": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary = validate_metrics_jsonl(metrics)
    assert summary["finite_loss_count"] == 1
    assert summary["continuous_claim_allowed"] is True

    metrics.write_text(
        json.dumps(
            {"type": "update", "step": 2, "epsilon": 1.0, "loss": float("nan"), "replay_size": 2}
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(EvidenceError, match="finite"):
        validate_metrics_jsonl(metrics)

    metrics.write_text(
        "\n".join(
            [
                json.dumps(
                    {"type": "update", "step": 2, "epsilon": 1.0, "loss": 0.5, "replay_size": 2}
                ),
                json.dumps(
                    {"type": "update", "step": 1, "epsilon": 1.0, "loss": 0.5, "replay_size": 2}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(EvidenceError, match="decreased"):
        validate_metrics_jsonl(metrics)


def test_metrics_resume_boundary_disables_continuous_claim(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        json.dumps(
            {
                "type": "resume_boundary",
                "status": "explicit_warm_restart",
                "step": 4,
                "episode": 1,
                "checkpoint": "data/checkpoint.pt",
                "warmup_transitions": 0,
                "warmup_required": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summary = validate_metrics_jsonl(metrics)
    assert summary["continuous_claim_allowed"] is False
