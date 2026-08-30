from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

import arcade_rl.jobs as jobs_module
from arcade_rl.jobs import (
    ActiveRunError,
    InvalidCheckpointIdError,
    InvalidRunIdError,
    JobError,
    JobManager,
    RunRecord,
    UnknownProfileError,
    atomic_write_json,
)
from arcade_rl.registry import Registry, RegistryError, sha256_file


class _FakeProcess:
    def __init__(
        self,
        pid: int = 4567,
        *,
        exit_on_term: bool = True,
        exit_on_kill: bool = True,
    ) -> None:
        self.pid = pid
        self.return_code: int | None = None
        self.exit_on_term = exit_on_term
        self.exit_on_kill = exit_on_kill
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.return_code

    def terminate(self) -> None:
        self.terminated = True
        if self.exit_on_term:
            self.return_code = -15

    def kill(self) -> None:
        self.killed = True
        if self.exit_on_kill:
            self.return_code = -9


class _FakeRegistry:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def upsert_run(self, payload: dict[str, object]) -> None:
        self.records.append(payload)


def _prepare_project(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "pong_smoke.toml").write_text("[environment]\n")


def test_profile_allowlist_and_run_id_validation(tmp_path: Path) -> None:
    manager = JobManager(tmp_path, process_factory=lambda *args, **kwargs: _FakeProcess())

    with pytest.raises(UnknownProfileError):
        manager.start("arbitrary_shell")
    with pytest.raises(InvalidRunIdError):
        manager.start("preflight", run_id="../escape")


def test_checkpoint_evaluation_profile_persists_only_fixed_request_inputs(
    tmp_path: Path,
) -> None:
    manager = JobManager(
        tmp_path,
        registry=_FakeRegistry(),
        process_factory=lambda *args, **kwargs: _FakeProcess(),
    )

    with pytest.raises(JobError, match="checkpoint_id is required"):
        manager.start("checkpoint_evaluate", run_id="missing-checkpoint")
    with pytest.raises(JobError, match="only accepted"):
        manager.start("preflight", run_id="wrong-profile", checkpoint_id="checkpoint-1")
    with pytest.raises(InvalidCheckpointIdError):
        manager.start("checkpoint_evaluate", run_id="bad-selector", checkpoint_id="../escape")

    state = manager.start(
        "checkpoint_evaluate",
        run_id="registered-eval",
        checkpoint_id="checkpoint-1",
    )

    assert state["request"] == {
        "profile": "checkpoint_evaluate",
        "checkpoint_id": "checkpoint-1",
        "protocol": "greedy-checkpoint-10-seed-v1",
        "episode_seeds": list(range(1000, 1010)),
        "episodes": 10,
        "device": "cpu",
        "epsilon": 0.0,
    }
    assert state["checkpoint_id"] == "checkpoint-1"
    assert "--checkpoint-id" in state["command"]


def test_packaged_source_state_is_explicit_when_git_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = jobs_module._RegistryAdapter(tmp_path, registry=_FakeRegistry())
    monkeypatch.setattr(
        jobs_module.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("git")),
    )

    state = adapter._source_state("a" * 64)

    assert state == {
        "git_revision": None,
        "git_available": False,
        "unborn": None,
        "dirty": None,
        "state": "packaged_image_without_git_metadata",
        "tree_digest": "a" * 64,
    }


def test_start_uses_argv_values_and_enforces_one_active_run(tmp_path: Path) -> None:
    _prepare_project(tmp_path)
    calls: list[dict[str, object]] = []
    process = _FakeProcess(pid=os.getpid())

    def fake_popen(command: list[str], **kwargs: object) -> _FakeProcess:
        calls.append({"command": command, **kwargs})
        return process

    manager = JobManager(tmp_path, process_factory=fake_popen)
    state = manager.start("preflight", run_id="safe-run_1")

    assert state["status"] == "running"
    assert state["run_id"] == "safe-run_1"
    command = calls[0]["command"]
    assert isinstance(command, list)
    assert "safe-run_1" in command
    assert calls[0]["shell"] is False
    assert Path(state["run_dir"]).is_absolute() is False

    with pytest.raises(ActiveRunError):
        manager.start("random_evaluate", run_id="second")


def test_cancel_uses_term_then_bounded_kill(tmp_path: Path) -> None:
    _prepare_project(tmp_path)
    process = _FakeProcess(exit_on_term=False)
    manager = JobManager(tmp_path, process_factory=lambda *args, **kwargs: process)
    manager.start("preflight", run_id="cancel-me")

    state = manager.cancel("cancel-me", term_timeout=0, kill_timeout=0)

    assert process.terminated is True
    assert process.killed is True
    assert state["status"] == "interrupted"
    assert state["reason"] == "cancelled by caller"


def test_cancel_keeps_worker_active_when_sigkill_does_not_stop_it(tmp_path: Path) -> None:
    _prepare_project(tmp_path)
    process = _FakeProcess(exit_on_term=False, exit_on_kill=False)
    manager = JobManager(tmp_path, process_factory=lambda *args, **kwargs: process)
    manager.start("preflight", run_id="stubborn-worker")

    with pytest.raises(JobError, match="still alive"):
        manager.cancel("stubborn-worker", term_timeout=0, kill_timeout=0)

    state = manager.poll("stubborn-worker")
    assert state["status"] == "running"
    assert state["reason"] == (
        "cancellation timed out after SIGKILL; registered worker is still alive"
    )
    with pytest.raises(ActiveRunError):
        manager.start("random_evaluate", run_id="blocked-by-stubborn-worker")


def test_startup_reconciles_dead_worker_to_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "data" / "jobs" / "stale-run"
    run_dir.mkdir(parents=True)
    record = RunRecord(
        run_id="stale-run",
        profile="preflight",
        status="running",
        run_dir="data/jobs/stale-run",
        created_at="2026-08-22T00:00:00+00:00",
        updated_at="2026-08-22T00:00:00+00:00",
        pid=987654,
    )
    atomic_write_json(run_dir / "state.json", record.to_dict())
    monkeypatch.setattr(jobs_module, "_pid_alive", lambda pid: False)

    manager = JobManager(tmp_path, registry=_FakeRegistry())
    state = manager.poll("stale-run")

    assert state["status"] == "interrupted"
    assert "startup reconciliation" in state["reason"]


def test_startup_reconciles_alive_pid_with_wrong_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "data" / "jobs" / "reused-pid"
    run_dir.mkdir(parents=True)
    record = RunRecord(
        run_id="reused-pid",
        profile="preflight",
        status="running",
        run_dir="data/jobs/reused-pid",
        created_at="2026-08-22T00:00:00+00:00",
        updated_at="2026-08-22T00:00:00+00:00",
        pid=1234,
    )
    atomic_write_json(run_dir / "state.json", record.to_dict())
    monkeypatch.setattr(jobs_module, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(jobs_module, "_pid_matches_worker", lambda pid, run_id, command=None: False)

    manager = JobManager(tmp_path, registry=_FakeRegistry())

    assert manager.poll("reused-pid")["status"] == "interrupted"


def test_poll_reconciles_alive_pid_with_wrong_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = JobManager(tmp_path, registry=_FakeRegistry())
    run_dir = tmp_path / "data" / "jobs" / "reused-poll"
    run_dir.mkdir(parents=True)
    record = RunRecord(
        run_id="reused-poll",
        profile="preflight",
        status="running",
        run_dir="data/jobs/reused-poll",
        created_at="2026-08-22T00:00:00+00:00",
        updated_at="2026-08-22T00:00:00+00:00",
        pid=1234,
    )
    atomic_write_json(run_dir / "state.json", record.to_dict())
    monkeypatch.setattr(jobs_module, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(jobs_module, "_pid_matches_worker", lambda pid, run_id, command=None: False)

    state = manager.poll("reused-poll")

    assert state["status"] == "interrupted"
    assert "identity" in state["reason"].lower()


def test_corrupt_state_blocks_manager_startup(tmp_path: Path) -> None:
    run_dir = tmp_path / "data" / "jobs" / "corrupt-run"
    run_dir.mkdir(parents=True)
    (run_dir / "state.json").write_text('{"status":', encoding="utf-8")

    with pytest.raises(JobError, match="invalid job state blocks execution"):
        JobManager(tmp_path, registry=_FakeRegistry())


@pytest.mark.parametrize(
    "updates",
    [
        {"status": "runnning"},
        {"profile": "arbitrary_shell"},
        {"run_id": "different-run"},
        {"result_path": "../../outside.json"},
        {"stdout_path": "/tmp/outside.log"},
        {"artifacts": {"stdout": {"path": "../../outside.log", "sha256": "a" * 64}}},
    ],
)
def test_semantically_corrupt_state_blocks_manager_startup(
    tmp_path: Path, updates: dict[str, object]
) -> None:
    run_dir = tmp_path / "data" / "jobs" / "corrupt-run"
    run_dir.mkdir(parents=True)
    record = RunRecord(
        run_id="corrupt-run",
        profile="preflight",
        status="running",
        run_dir="data/jobs/corrupt-run",
        created_at="2026-08-22T00:00:00+00:00",
        updated_at="2026-08-22T00:00:00+00:00",
        pid=1234,
    ).to_dict()
    record.update(updates)
    atomic_write_json(run_dir / "state.json", record)

    with pytest.raises(JobError, match="invalid job state blocks execution"):
        JobManager(tmp_path, registry=_FakeRegistry())


def test_symlinked_state_output_outside_project_blocks_manager_startup(tmp_path: Path) -> None:
    run_dir = tmp_path / "data" / "jobs" / "symlink-run"
    run_dir.mkdir(parents=True)
    outside_result = tmp_path.parent / f"{tmp_path.name}-outside-result.json"
    outside_result.write_text('{"status":"complete"}\n', encoding="utf-8")
    (run_dir / "result.json").symlink_to(outside_result)
    record = RunRecord(
        run_id="symlink-run",
        profile="preflight",
        status="running",
        run_dir="data/jobs/symlink-run",
        created_at="2026-08-22T00:00:00+00:00",
        updated_at="2026-08-22T00:00:00+00:00",
        pid=1234,
        result_path="data/jobs/symlink-run/result.json",
    )
    atomic_write_json(run_dir / "state.json", record.to_dict())
    try:
        with pytest.raises(JobError, match="invalid job state blocks execution"):
            JobManager(tmp_path, registry=_FakeRegistry())
    finally:
        outside_result.unlink(missing_ok=True)


def test_cancel_does_not_signal_a_pid_with_wrong_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = JobManager(tmp_path, registry=_FakeRegistry())
    run_dir = tmp_path / "data" / "jobs" / "reused-cancel"
    run_dir.mkdir(parents=True)
    record = RunRecord(
        run_id="reused-cancel",
        profile="preflight",
        status="running",
        run_dir="data/jobs/reused-cancel",
        created_at="2026-08-22T00:00:00+00:00",
        updated_at="2026-08-22T00:00:00+00:00",
        pid=1234,
    )
    atomic_write_json(run_dir / "state.json", record.to_dict())
    signals: list[tuple[int, int]] = []
    monkeypatch.setattr(jobs_module, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(jobs_module, "_pid_matches_worker", lambda pid, run_id, command=None: False)
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append((pid, sig)))

    state = manager.cancel("reused-cancel", term_timeout=0, kill_timeout=0)

    assert signals == []
    assert state["status"] == "interrupted"
    assert "identity" in state["reason"].lower()


def test_pid_identity_requires_the_exact_persisted_worker_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = [
        "/project/.venv/bin/python3",
        "-m",
        "arcade_rl.worker",
        "--profile",
        "smoke_pipeline",
        "--run-id",
        "safe-run",
    ]
    monkeypatch.setattr(jobs_module, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(
        jobs_module.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            0,
            stdout=" ".join(["/Framework/Python.app/Contents/MacOS/Python", *expected[1:]]),
            stderr="",
        ),
    )
    assert jobs_module._pid_matches_worker(1234, "safe-run", expected)

    spoofed = [*expected, "--label", "unrelated"]
    monkeypatch.setattr(
        jobs_module.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout=" ".join(spoofed), stderr=""
        ),
    )
    assert not jobs_module._pid_matches_worker(1234, "safe-run", expected)


def test_atomic_json_write_replaces_target_without_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "state.json"
    atomic_write_json(target, {"status": "pending", "value": 1})
    atomic_write_json(target, {"status": "running", "value": 2})

    assert json.loads(target.read_text()) == {"status": "running", "value": 2}
    assert list(target.parent.glob("*.tmp")) == []
    assert list(target.parent.glob(".*.tmp")) == []


def test_registry_sync_is_used_and_failure_blocks_worker_start(tmp_path: Path) -> None:
    _prepare_project(tmp_path)
    registry = _FakeRegistry()
    process_calls: list[object] = []
    manager = JobManager(
        tmp_path,
        registry=registry,
        process_factory=lambda *args, **kwargs: process_calls.append(args) or _FakeProcess(),
    )

    state = manager.start("preflight", run_id="registry-run")
    assert state["status"] == "running"
    assert registry.records[-1]["run_id"] == "registry-run"

    class _BrokenRegistry:
        def upsert_run(self, payload: dict[str, object]) -> None:
            raise RuntimeError("sqlite unavailable")

    broken_manager = JobManager(
        tmp_path / "broken",
        registry=_BrokenRegistry(),
        process_factory=lambda *args, **kwargs: process_calls.append(args) or _FakeProcess(),
    )
    with pytest.raises(JobError, match="sqlite unavailable"):
        broken_manager.start("preflight", run_id="blocked")
    assert len(process_calls) == 1


def test_completed_ingestion_rolls_back_all_registry_rows_on_transition_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prepare_project(tmp_path)
    registry = Registry(tmp_path / "data" / "arcade_rl.sqlite3", project_root=tmp_path)
    manager = JobManager(
        tmp_path,
        registry=registry,
        process_factory=lambda *args, **kwargs: _FakeProcess(pid=os.getpid()),
    )
    manager.start("preflight", run_id="rollback-run")
    state_path = tmp_path / "data" / "jobs" / "rollback-run" / "state.json"
    record = RunRecord.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
    preflight_path = state_path.parent / "preflight.json"
    preflight_path.write_text(
        '{"env_id":"ALE/Pong-v5","action_space":"Discrete(6)",'
        '"observation_space":"Box(4,84,84)"}\n',
        encoding="utf-8",
    )
    result_path = tmp_path / str(record.result_path)
    atomic_write_json(
        result_path,
        {
            "status": "complete",
            "preflight": {
                "env_id": "ALE/Pong-v5",
                "action_space": "Discrete(6)",
                "observation_space": "Box(4,84,84)",
            },
            "artifacts": {
                "preflight": {
                    "path": preflight_path.relative_to(tmp_path).as_posix(),
                    "sha256": sha256_file(preflight_path),
                }
            },
        },
    )
    record.status = "complete"
    record.return_code = 0
    atomic_write_json(state_path, record.to_dict())

    def reject_transition(*args: object, **kwargs: object) -> None:
        raise RegistryError("forced completion rejection")

    monkeypatch.setattr(registry, "transition_run", reject_transition)
    with pytest.raises(RegistryError, match="forced completion rejection"):
        manager.poll("rollback-run")

    assert registry.get_run("rollback-run")["status"] == "running"  # type: ignore[index]
    assert registry.list_artifacts("rollback-run") == []
    registry.close()


def test_rejected_terminal_evidence_becomes_failed_in_both_state_layers(
    tmp_path: Path,
) -> None:
    _prepare_project(tmp_path)
    registry = Registry(tmp_path / "data" / "arcade_rl.sqlite3", project_root=tmp_path)
    manager = JobManager(
        tmp_path,
        registry=registry,
        process_factory=lambda *args, **kwargs: _FakeProcess(pid=os.getpid()),
    )
    manager.start("preflight", run_id="rejected-run")
    state_path = tmp_path / "data" / "jobs" / "rejected-run" / "state.json"
    record = RunRecord.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
    result_path = tmp_path / str(record.result_path)
    atomic_write_json(
        result_path,
        {"status": "complete", "preflight": {}, "artifacts": {}},
    )
    record.status = "complete"
    record.return_code = 0
    atomic_write_json(state_path, record.to_dict())

    state = manager.poll("rejected-run")

    assert state["status"] == "failed"
    assert "registry" in state["reason"].lower()
    assert registry.get_run("rejected-run")["status"] == "failed"  # type: ignore[index]
    assert registry.list_artifacts("rejected-run") == []
    registry.close()


def test_restart_reconciles_worker_complete_state_into_registry(
    tmp_path: Path,
) -> None:
    _prepare_project(tmp_path)
    registry = Registry(tmp_path / "data" / "arcade_rl.sqlite3", project_root=tmp_path)
    manager = JobManager(
        tmp_path,
        registry=registry,
        process_factory=lambda *args, **kwargs: _FakeProcess(pid=os.getpid()),
    )
    manager.start("preflight", run_id="restart-complete")
    state_path = tmp_path / "data" / "jobs" / "restart-complete" / "state.json"
    record = RunRecord.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
    preflight_path = state_path.parent / "preflight.json"
    preflight_path.write_text(
        '{"env_id":"ALE/Pong-v5","action_space":"Discrete(6)",'
        '"observation_space":"Box(4,84,84)"}\n',
        encoding="utf-8",
    )
    atomic_write_json(
        tmp_path / str(record.result_path),
        {
            "status": "complete",
            "preflight": {
                "env_id": "ALE/Pong-v5",
                "action_space": "Discrete(6)",
                "observation_space": "Box(4,84,84)",
            },
            "artifacts": {
                "preflight": {
                    "path": preflight_path.relative_to(tmp_path).as_posix(),
                    "sha256": sha256_file(preflight_path),
                }
            },
        },
    )
    record.status = "complete"
    record.return_code = 0
    atomic_write_json(state_path, record.to_dict())

    restarted = JobManager(tmp_path, registry=registry)

    assert restarted.poll("restart-complete")["status"] == "complete"
    assert registry.get_run("restart-complete")["status"] == "completed"  # type: ignore[index]
    assert registry.list_artifacts("restart-complete")

    state_after_reconcile = state_path.read_text(encoding="utf-8")
    # A subsequent startup/list must not keep rewriting an already reconciled
    # terminal record.
    JobManager(tmp_path, registry=registry).list_runs()
    assert state_path.read_text(encoding="utf-8") == state_after_reconcile
    registry.close()


def test_restart_rejects_invalid_complete_evidence_in_both_state_layers(
    tmp_path: Path,
) -> None:
    _prepare_project(tmp_path)
    registry = Registry(tmp_path / "data" / "arcade_rl.sqlite3", project_root=tmp_path)
    manager = JobManager(
        tmp_path,
        registry=registry,
        process_factory=lambda *args, **kwargs: _FakeProcess(pid=os.getpid()),
    )
    manager.start("preflight", run_id="restart-invalid")
    state_path = tmp_path / "data" / "jobs" / "restart-invalid" / "state.json"
    record = RunRecord.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
    atomic_write_json(
        tmp_path / str(record.result_path),
        {"status": "complete", "preflight": {}, "artifacts": {}},
    )
    record.status = "complete"
    record.return_code = 0
    atomic_write_json(state_path, record.to_dict())

    JobManager(tmp_path, registry=registry)

    local_state = RunRecord.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
    assert local_state.status == "failed"
    assert registry.get_run("restart-invalid")["status"] == "failed"  # type: ignore[index]
    assert registry.list_artifacts("restart-invalid") == []
    registry.close()
