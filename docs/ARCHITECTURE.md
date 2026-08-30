# ArcadeRL Studio Architecture

**Decision:** one local Python service, embedded SQLite, verified filesystem artifacts, and one subprocess per run.
**Implementation status:** the v0.2 local engineering gate, independent no-blocker release review, public repository, and hosted CI pass.
**Decision date:** 2026-08-22
**Last reviewed:** 2026-08-30

## Context and boundary

The reusable DQN core can process stacked image observations, train, checkpoint, evaluate, and render a policy. ArcadeRL Studio adds the product lifecycle around that core: stable identity, evidence validation, reliable execution, a queryable API, a browser dashboard, registered inference playback, and descriptive evaluation comparison.

The boundary is deliberately narrow: one local operator, no remote credentials, no public model binary, no hosted services, and no unsupported scale claim. Pong and PixelCatch are the two implemented environments; DQN is the only algorithm. `EnvironmentAdapter`, `Policy`, and `Agent` protocols define the orchestration seam without implying support that has not passed the product gates.

## System shape

```text
Local browser
    |
    v
FastAPI + vanilla dashboard ---- GET health/runs/metrics/models/evaluations/playback
    |                             POST job/create/cancel
    v
JobManager -- single-run lock --> one validated worker subprocess
    |                                    |
    |                                    v
    |                              DQN + environment adapter
    |                               /                 \
    |                       ALE/Pong        ArcadeRL/PixelCatch-v0
    |                                    |
    v                                    v
SQLite registry <-------------- verified filesystem artifacts
                                  metrics, checkpoint, evaluation,
                                  playback manifest and PNG frames
```

There is no Redis, Celery, Postgres, cloud bucket, authentication service, Node application, or external frontend runtime.

## Implemented package responsibilities

The project remains one installable `src/arcade_rl` package. Its current, intentionally flat module shape is:

```text
src/arcade_rl/
  contracts.py        EnvironmentAdapter, Policy, and Agent protocols
  config.py           strict TOML configuration and normalized digests
  env.py              ALE registration and Pong preprocessing adapter
  environments/       dependency-free PixelCatch environment adapter
  dqn.py              action selection and DQN update primitives
  network.py          convolutional Q-network
  replay.py           bounded replay buffer
  schedules.py        exploration schedule
  checkpoint.py       trusted-local checkpoint validation and restore
  training.py         validated DQN training engine
  evaluation.py       checkpoint and random-policy evaluation engine
  comparison.py       registry-resolved protocol matching and descriptive deltas
  runtime.py          platform, dependency, source, and device manifests
  registry.py         SQLite schema, immutable records, transitions, queries
  evidence.py         strict import of sanitized historical records
  jobs.py             profile allowlist, lifecycle, lock, ingestion, recovery
  worker.py           subprocess profile execution
  playback.py         real frame capture and verified artifact serving
  api/app.py          FastAPI routes and request validation
  web/app.py          Uvicorn entry point and static dashboard hosting
  web/static/         semantic HTML, CSS, and dependency-free JavaScript
```

The orchestration layers call the existing DQN engine rather than duplicating algorithm code. PixelCatch reuses its stacked `uint8` image and discrete-action contract, proving environment routing with little new machinery. A future algorithm must implement the small contracts and a validated named profile; arbitrary plugin loading is not a v0.2 feature.

## State and artifact model

SQLite at `data/arcade_rl.sqlite3` is the queryable lifecycle index. Files remain the payloads. Runtime paths are ignored:

```text
data/jobs/<run-id>/
data/models/<model-id>/
data/runs/<run-id>/
```

### Run

A run record has a stable ID and schema version; `planned`, `running`, `completed`, `failed`, `interrupted`, or `imported` status; UTC timestamps; algorithm/environment identifiers; seed and resolved device; normalized specification; config/source/runtime digests; runtime versions; command; parent and warm-restart fields; bounded claim; limitations; and transition history.

Transitions are explicit and terminal records are immutable. Completion is profile-specific: preflight requires its report, random evaluation requires reconciled episode evidence, smoke training requires validated metrics and a checkpoint, each full pipeline additionally requires a training-complete checkpoint, evaluation, model, manifest, and real frames, and fixed checkpoint evaluation requires its target provenance plus exactly one immutable JSON evaluation artifact.

### Checkpoint and model

A checkpoint record binds stable ID, run, step, status, training-complete flag, format, config/source digests, parent checkpoint, included state components, replay/emulator flags, verified-load time, path, bytes, and SHA-256. Registration reads trusted local PyTorch metadata and rejects path, step, status, completion, config, or digest mismatches.

A model record supplies the dashboard/playback identity for the registered checkpoint. Historical imported checkpoint identity is retained even though its bytes are unavailable; it cannot be loaded or played back.

### Evaluation and artifact

An evaluation binds a run and optional checkpoint to policy mode, explicit episode seeds, epsilon, environment/config/source/runtime identity, raw per-episode terminal/truncation records, reward semantics, command, caveats, and recomputed aggregates. Checkpoint-policy evaluation requires epsilon `0`; counts and population SD are reconciled from raw episodes. The `checkpoint_evaluate` profile further fixes CPU, ordered seeds `1000..1009`, episode count, and target checkpoint ID.

Artifacts record owner IDs, type/role, relative path, MIME type, bytes, SHA-256, availability, and immutability. Metrics accept only known event types with monotonic steps, finite losses, terminal flags, and completion counters.

Comparison accepts two explicit evaluation IDs, resolves both evaluation/checkpoint/training-run/evaluation-run/artifact chains, and computes deltas only when environment, config digest, evaluator source digest, reward semantics, and ordered episode seeds match. Runtime/device differences are warnings. The output is descriptive: no winner, significance, confidence interval, or training-stability claim is calculated.

## Write and recovery semantics

- Job/state JSON, checkpoint placement, evaluation JSON, metrics, and playback manifests use temporary siblings and atomic replacement.
- Final artifact creation and the run transition occur inside one registry transaction.
- The job manager holds one process lock; a second active run is rejected.
- PID reuse is guarded by comparing the exact persisted worker arguments and run ID after normalizing the platform's Python launcher path.
- Startup reconciles a stale `running` worker as `interrupted` after identity checks.
- Malformed job state fails closed and remains visible as an operational error.
- Registered artifact reads verify path, byte count, and SHA-256 before returning content.

Replay contents and emulator state are not serialized. A resume must name its parent checkpoint digest and boundary, set both serialization flags false, and be recorded as a discontinuous warm restart. It is barred from a continuous-run claim.

## API contract

The implemented public routes are:

| Route | Purpose |
|---|---|
| `GET /api/health` | Service, bind, registry, job, and playback readiness |
| `GET /api/runs` | Registry records plus active local job state |
| `GET /api/runs/{run_id}` | Run, validated metrics, checkpoints, and evaluations |
| `GET /api/runs/{run_id}/metrics` | Registered metric events |
| `POST /api/jobs` | Start one named profile |
| `GET /api/jobs/{run_id}` | Poll subprocess state, PID, result, and terminal reason |
| `POST /api/jobs/{run_id}/cancel` | Interrupt an active local worker |
| `GET /api/checkpoints[/{id}]` | Query immutable checkpoint records |
| `GET /api/models[/{id}]` | Query registered playback model identities |
| `GET /api/evaluations[/{id}]` | Query raw and aggregated evaluation evidence |
| `GET /api/comparisons/checkpoints` | Compare two explicit, registry-backed checkpoint evaluations |
| `GET /api/playback/{model_id}/manifest` | Read verified rollout metadata |
| `GET /api/playback/{model_id}/frame/{index}` | Read a verified PNG frame |

OpenAPI is available at `/api/docs`. Job payloads accept only `profile`, except `checkpoint_evaluate`, which also requires one validated `checkpoint_id`. Unexpected overrides fail with a structured client error. A second active run returns conflict, missing artifacts return a truthful gated/not-found state, and trusted-host middleware rejects unexpected hosts.

## Dashboard and playback

The same process serves semantic HTML, local CSS/JavaScript, and an inline SVG metric chart. The dashboard can create, poll, cancel, and select a run; launch a registered-checkpoint evaluation; inspect lifecycle/provenance/evaluation; compare protocol-matched records; chart real step or episode events; and play a registered frame sequence. It has no mock fallback.

The Pong smoke profile runs a greedy checkpoint policy and stores 24 genuine `160 x 210` `rgb_array` PNG frames. PixelCatch uses its genuine `84 x 84` RGB environment frames. Each frame is hash-linked to the model, checkpoint, evaluation, and manifest. Imported evidence with no checkpoint bytes renders an unavailable state.

Browser verification covered a `1440`-pixel desktop viewport and a `390`-pixel mobile viewport, including no horizontal overflow, keyboard focus, labels, minimum `44`-pixel controls, contrast, create/poll/cancel, real chart data, playback, and error states.

## Container and CI shape

The CPU image uses a digest-pinned Python `3.13.15` slim base and pinned `uv 0.11.18`. It runs as UID `10001` with a read-only root filesystem, all capabilities dropped, `no-new-privileges`, bounded `tmpfs`, one persisted `/app/data` volume, and an HTTP healthcheck. Compose publishes only `127.0.0.1:8000`. A real container pipeline and volume persistence across restart have passed locally.

`.github/workflows/ci.yml` pins action SHAs, `uv 0.11.18`, and uv-managed Linux Python `3.13.13`. It runs locked setup, public-boundary and non-integration tests, dependency-free PixelCatch integration, a direct ALE probe and conditional Pong integration, Ruff lint/format, JavaScript syntax, and package build. Local macOS uses Python `3.13.12`, while the container uses Linux Python `3.13.15`; these pins do not claim bit-for-bit cross-platform identity. Release-commit hosted run [33323111259](https://github.com/NavidBroumandfar/arcade-rl-studio/actions/runs/33323111259) passed the entire path, including Pong/ALE integration.

## Decisions and trade-offs

The chronological rationale and revisit triggers live in [DECISIONS.md](DECISIONS.md). This table is the compact current-state summary.

| Decision | Selected | Why |
|---|---|---|
| Registry | SQLite plus files | Queryable, inspectable, portable state for one local writer |
| Jobs | One subprocess per run | Isolation, cancellation, persisted exit evidence, no queue service |
| API/UI | FastAPI plus vanilla assets | One command, offline operation, no frontend build dependency |
| Extensibility | Small typed protocols and six named profiles | PixelCatch proves the environment seam; a second algorithm is still required to prove algorithm extensibility |
| Evidence | Immutable records and byte hashes | Results remain auditable after UI or report changes |

## Non-goals

- Distributed, cloud, or multi-host training.
- Multi-user authentication, tenancy, public hosting, or production deployment.
- PPO, Rainbow, actor-critic, sweeps, winner selection, or general game support.
- Exact checkpoint continuation without replay and emulator serialization.
- Generalizing one local Pong result to other seeds, games, or human performance.
