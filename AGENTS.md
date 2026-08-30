# ArcadeRL Studio Working Agreement

## Product boundary

- ArcadeRL Studio is a public-safe, local-first reinforcement-learning product.
- Keep the system environment- and algorithm-extensible even while Pong/DQN is the first proven adapter.
- Prefer one inspectable Python service and file-backed artifacts until scale evidence justifies more services.
- Do not copy private source material, personal identifiers, ROMs, secrets, or large checkpoints.
- Curated historical evidence must retain its source digest, configuration, runtime versions, evaluation protocol, and limitations.

## Evidence and reliability

- Never infer learning quality from code presence or a partial run.
- Every run and model record must distinguish planned, running, completed, failed, interrupted, and imported states.
- Checkpoint resumes are warm restarts unless replay and environment state are explicitly restored; keep that limitation visible.
- Job execution must use named, validated profiles. Do not expose arbitrary shell commands through the API.
- Local data under `data/` is runtime state; public-safe fixtures and evidence belong under `evidence/`.

## Engineering workflow

- Read `docs/STATUS.md` and `docs/ROADMAP.md` before substantial changes.
- Use `uv run arcade-rl run --profile smoke_pipeline` for the canonical registered train/evaluate/playback flow. The focused `arcade-rl-train` and `arcade-rl-evaluate` commands are engine tools and do not replace registry provenance.
- Run focused tests first, then `uv run pytest -m "not integration" -q`, `uv run pytest -m integration -q`, `uv run ruff check src tests`, the public-boundary suite, and `uv build`.
- Verify the dashboard at desktop and mobile widths after visual changes.
- Keep `data/arcade_rl.sqlite3` and `data/{jobs,models,runs}` ignored. Registry imports are immutable and fail closed; archive disposable local runtime state before intentionally rebuilding it against a changed evidence schema.
- Docker must retain the explicit Linux CPU-only PyTorch source, non-root user, loopback Compose mapping, read-only root, persisted data volume, and healthcheck.
- Treat a packaged image without Git as explicit `packaged_image_without_git_metadata`; its canonical source tree digest remains required.
- Preserve existing work and keep edits scoped. Agents must not revert one another's changes.
- Do not commit, push, publish, deploy, create remotes, or expose credentials without explicit authorization.
