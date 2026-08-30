# ArcadeRL Studio: Product and Architecture Audit

**Date:** 2026-08-22
**Last reconciled:** 2026-08-30
**Status:** v0.2 engineering gate, independent no-blocker release review, public repository, hosted CI, and source release passed.

## Product outcome

ArcadeRL Studio turns a validated DQN engine into a locally demonstrable experiment product. A user can start a named bounded profile, observe its subprocess lifecycle, query its registry evidence, inspect real metrics and evaluation provenance, cancel an active job, and view genuine inference frames from a registered checkpoint.

Pong/DQN remains the learning-evidence proof point. The dependency-free PixelCatch task now passes the same DQN/image lifecycle and proves a second environment adapter. It does not prove another algorithm or general environment support.

## Foundation and product layer

| Capability | Current implementation | Evidence result |
|---|---|---|
| Configuration and environment | Strict TOML, ALE/Pong adapter, seeded PixelCatch adapter, image observations | Both environments pass bounded product pipelines |
| DQN engine | Q-network, replay, target updates, epsilon schedule, checkpoint/evaluation | Original semantics retained behind product wrappers |
| Extensibility seam | `EnvironmentAdapter`, `Policy`, `Agent` protocols | Environment seam proven by Pong and PixelCatch; only DQN implemented |
| Provenance registry | Transactional SQLite plus immutable filesystem records | Stable IDs, lifecycle, digests, raw evaluation, artifacts queryable |
| Job reliability | One allowlisted subprocess, lock, PID/command validation, logs, cancel/recovery | Complete/failure/interruption/corrupt-state paths tested |
| API/dashboard | FastAPI plus same-process vanilla assets | Health, lifecycle, metrics, models, evaluations, comparison, playback verified |
| Evaluation depth | Fixed CPU epsilon-`0` checkpoint protocol over seeds `1000..1009` | Raw episodes, aggregates, target identity, and immutable artifact validated |
| Comparison | Registry-resolved protocol matching and descriptive deltas | No manual values, winner, significance, or training-stability claim |
| Inference playback | Greedy checkpoint rollout with `rgb_array` capture | 24 real `160 x 210` PNG frames in the smoke pipeline |
| Packaging | uv lock, wheel/sdist, CPU Docker/Compose, CI workflow | Local setup/build/container and hosted CI pass |
| Public evidence | Sanitized JSON/CSV/SVG with manifest-linked provenance | Imported idempotently; historical checkpoint bytes unavailable |

## Architecture decision

The implemented v0.2 shape is one installable Python package, SQLite at `data/arcade_rl.sqlite3`, ignored artifacts under `data/{jobs,models,runs}`, one subprocess per run, FastAPI/Uvicorn, and a dependency-free dashboard. It is the smallest architecture that supplies durable queries, isolation, cancellation, comparison, playback, and inspectable provenance for a one-user local product.

Celery, Redis, Postgres, Node, cloud storage, external services, and a plugin marketplace remain unnecessary without scale evidence.

## Acceptance evidence

- [x] The independent source root was verified and left unchanged; its `.git`, local environments, caches, private files, and runtime artifacts were not copied.
- [x] The destination began as an independent unborn repository and is now public at <https://github.com/NavidBroumandfar/arcade-rl-studio> without inheriting source Git history.
- [x] The public-boundary suite scans all unignored public candidates and rejects prohibited paths, tokens, model/archive types, oversized files, and private framing.
- [x] Historical evidence retains configuration, source/runtime identity, hashes, raw evaluation records, claims, and limitations.
- [x] Frozen uv setup and wheel/sdist build pass.
- [x] Preflight verifies runtime versions, device, environment reset/step, observation contract, and action space.
- [x] The canonical 256-transition `smoke_pipeline` registers metrics, checkpoint/model, greedy evaluation, manifest, and 24 real frames.
- [x] Registry records are strict, transactional, immutable, stable-ID, and queryable by run/checkpoint/model/evaluation/artifact ID.
- [x] Config/source/runtime/device/seed/command and artifact path/bytes/hash evidence is captured and mismatch-tested.
- [x] Raw evaluation episodes reconcile explicit seeds, epsilon, population SD, and terminal/truncation counts.
- [x] `checkpoint_evaluate` fixes CPU, epsilon `0`, seeds `1000..1009`, validates the registered target, and registers exactly one immutable evaluation artifact.
- [x] Checkpoint comparison fails closed on incomplete provenance, withholds deltas for protocol mismatches, and makes no inferential or winner claim.
- [x] `pixel_catch_pipeline` carries a dependency-free second environment through DQN training, checkpoint, evaluation, registry, and real frame playback.
- [x] Failed, cancelled, interrupted, stale, PID-mismatched, and malformed-state outcomes remain explicit.
- [x] API health, run detail/metrics, job create/poll/cancel, checkpoints/models, evaluations, and playback routes are tested.
- [x] Dashboard charts real records and handles empty, error, unavailable-playback, desktop, and mobile states.
- [x] Playback is real registered-checkpoint inference; a missing checkpoint never produces simulated success.
- [x] CPU Docker/Compose health, UID `10001`, read-only/drop-cap restrictions, real pipeline, and volume persistence pass locally.
- [x] Container base digest, `uv`, CI actions, and CI Python/uv runtimes are pinned; local macOS `3.13.12`, hosted CI Linux `3.13.13`, and container Linux `3.13.15` remain explicit and distinct.
- [x] The Starlette test client uses `httpx2` without its prior compatibility warning; registry/test connections close without leaked `ResourceWarning` reports.
- [x] CI configuration covers locked setup, boundary, non-integration, PixelCatch, conditional ALE, Ruff, format, JavaScript, and build gates.
- [x] Portfolio claims preserve the single-training-seed/local-protocol boundary and distinguish smoke verification from learning evidence.
- [x] The consolidated 265-test zero-warning suite, public/leak scans, browser, build, and restricted-container checks pass.
- [x] Independent v0.2 product, UX, reliability, privacy, security, provenance, and release review issued GO with no blocking findings.
- [x] Release-commit hosted CI run [33323111259](https://github.com/NavidBroumandfar/arcade-rl-studio/actions/runs/33323111259) passes all configured gates, including real Pong/ALE integration.
- [x] Public source tag/release [`v0.2.0`](https://github.com/NavidBroumandfar/arcade-rl-studio/releases/tag/v0.2.0) resolves to green commit `542c5bc`.
- [x] The prior independent product, UX, reliability, privacy, security, and release review found no blocking issue for the local v0.1 gate on 2026-08-22.

## Honest product limits

The imported checkpoint identity is registered but its bytes are not public, so only locally generated checkpoints can support playback. The bounded Pong and PixelCatch pipelines verify plumbing, not learning. Repeated evaluation of one checkpoint is not multi-training-seed evidence. Replay and emulator state are not serialized, so resume is a discontinuous warm restart. The service is loopback-only/no-auth, single-user, single-worker, and not production hardened. Runtime pins do not imply cross-platform bit identity.

## Authority boundary

Local implementation, tests, browser checks, container checks, the public repository, commits, push, hosted CI, and final-gated source release were authorized and are complete. Deployment, credential exposure, production mutation, purchases, hosted services, package-registry publication, public checkpoints, and publication of model binaries remain unauthorized.
