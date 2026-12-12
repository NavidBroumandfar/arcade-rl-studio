# ArcadeRL Studio

[![ArcadeRL Studio. Replay a training run and trace it to the model that produced it.](docs/visuals/cover.svg)](https://github.com/NavidBroumandfar/arcade-rl-studio/wiki)

[Project guide](https://github.com/NavidBroumandfar/arcade-rl-studio/wiki) · [Worked example](https://github.com/NavidBroumandfar/arcade-rl-studio/wiki/Walkthrough) · [Design decisions](https://github.com/NavidBroumandfar/arcade-rl-studio/wiki/Architecture)

[![CI](https://github.com/NavidBroumandfar/arcade-rl-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/NavidBroumandfar/arcade-rl-studio/actions/workflows/ci.yml)

**Which model made that move?** Start with a replay, then trace it back to the saved policy, the evaluation and the settings used for training. ArcadeRL Studio runs these reinforcement learning experiments locally. Each named run has its own process, an append-only SQLite record and a set of immutable files.

<picture>
  <source media="(max-width: 760px)" srcset="docs/visuals/workflow-mobile.svg">
  <img width="100%" src="docs/visuals/workflow.svg" alt="One recorded checkpoint connects evaluation metrics and real playback frames to the same training run.">
</picture>

[Run registry](src/arcade_rl/registry.py) · [Evaluation](src/arcade_rl/evaluation.py) · [Playback checks](src/arcade_rl/playback.py)

Pong and the dependency-free PixelCatch task are the two implemented environments for the convolutional DQN. Small `EnvironmentAdapter`, `Policy`, and `Agent` protocols keep the orchestration boundary replaceable. PixelCatch proves the environment seam and shared image-based lifecycle; it does not prove algorithm extensibility.

## Product status

The v0.2 local feature set, consolidated engineering gate, independent no-blocker release review, public repository, and hosted CI are complete:

- named, bounded profiles run in isolated subprocesses;
- lifecycle state, logs, source/config/runtime digests, checkpoints, evaluations, and artifacts are registered;
- the FastAPI service and same-process dashboard expose real run records and step metrics;
- a completed `smoke_pipeline` produces a registered checkpoint, a greedy evaluation, and 24 genuine `160 x 210` `rgb_array` PNG frames;
- `checkpoint_evaluate` runs a fixed CPU, epsilon-`0` protocol over seeds `1000..1009`, stores one immutable evaluation artifact, and supports registry-backed descriptive comparisons;
- `pixel_catch_pipeline` proves a second, asset-free environment through the same train, checkpoint, evaluation, registry, and real-playback lifecycle;
- create, poll, cancel, unavailable-artifact, desktop, and mobile states have been exercised in a browser;
- the CPU container has passed health, non-root, restricted-runtime, real-pipeline, and persistent-volume checks.

This is a local portfolio product, not a hosted or production-hardened service. The public source repository, hosted CI, and [`v0.2.0` source release](https://github.com/NavidBroumandfar/arcade-rl-studio/releases/tag/v0.2.0) are live. No deployment, hosted service, package-registry publication, or public checkpoint is part of the documented product state.

## Quick start

Prerequisites are [uv](https://docs.astral.sh/uv/) and a local environment capable of running the included ALE/Pong dependency.

```bash
uv sync --all-groups --frozen
uv run arcade-rl run --profile smoke_pipeline
uv run arcade-rl serve --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The dashboard lists imported historical evidence and locally executed runs, shows registered provenance and metrics, and gates playback truthfully when checkpoint bytes or verified frames are unavailable.

The canonical `run` command is the supported product workflow. It owns the job lifecycle, SQLite records, artifact hashing, checkpoint verification, evaluation, and playback capture.

## Named profiles

| Profile | Purpose | Registered output |
|---|---|---|
| `preflight` | Verify runtime versions, device, environment reset/step, shapes, and action space | Preflight artifact and terminal run state |
| `random_evaluate` | Run one seeded random-policy episode | Raw episode record and reconciled evaluation aggregates |
| `smoke_train` | Exercise a bounded 128-transition training path | Validated metrics and checkpoint evidence |
| `smoke_pipeline` | Exercise the complete 256-transition product path | Metrics, checkpoint/model, one-episode greedy evaluation, and 24 real frames |
| `pixel_catch_pipeline` | Exercise the same DQN/image lifecycle on `ArcadeRL/PixelCatch-v0` | Metrics, checkpoint/model, evaluation, and genuine PixelCatch frames |
| `checkpoint_evaluate` | Re-evaluate one registered checkpoint with the fixed CPU protocol | Ten raw episodes for seeds `1000..1009` and one immutable evaluation artifact |

Profiles are a closed allowlist. The API does not accept arbitrary commands, paths, devices, or step overrides.

## Dashboard and API

The dashboard is served by the same Python process as the API, with no Node runtime or external service. The default host is `127.0.0.1`; there is no authentication, so it must not be exposed publicly.

Useful routes include:

- `GET /api/health`
- `GET /api/runs` and `GET /api/runs/{run_id}`
- `GET /api/runs/{run_id}/metrics`
- `POST /api/jobs`, `GET /api/jobs/{run_id}`, and `POST /api/jobs/{run_id}/cancel`
- `GET /api/checkpoints`, `/api/models`, and `/api/evaluations`
- `GET /api/comparisons/checkpoints?left_evaluation_id=...&right_evaluation_id=...`
- `GET /api/playback/{model_id}/manifest`
- `GET /api/playback/{model_id}/frame/{frame_index}`

For example:

```bash
curl --fail http://127.0.0.1:8000/api/health
curl --fail \
  --request POST \
  --header 'Content-Type: application/json' \
  --data '{"profile":"smoke_pipeline"}' \
  http://127.0.0.1:8000/api/jobs
```

`checkpoint_evaluate` is the only profile that accepts another input, and it must be a registered checkpoint ID:

```bash
uv run arcade-rl run \
  --profile checkpoint_evaluate \
  --checkpoint-id <registered-checkpoint-id>
```

The comparison response calculates deltas only when environment, config digest, evaluator source digest, reward semantics, and ordered episode seeds match. It reports raw registry evidence, population SD, warnings, and caveats. It does not select a winner, calculate significance, or establish training stability.

API documentation is available at <http://127.0.0.1:8000/api/docs> while the local service is running.

## Runtime data and provenance

Tracked source and sanitized evidence live in the repository. Mutable local state is ignored under `data/`:

```text
data/
  arcade_rl.sqlite3
  jobs/<run-id>/              # state, PID, exit code, stdout, stderr
  models/<model-id>/          # checkpoint bytes
  runs/<run-id>/              # metrics, evaluation, manifests, frames
```

The registry records stable IDs, schema version, lifecycle timestamps, seed, device, environment and reward semantics, normalized configuration and digest, source revision/tree state, runtime versions, commands, parent/resume boundaries, artifact paths, byte sizes, MIME types, and SHA-256 hashes. Completion is profile-specific and fails closed when required evidence is missing or inconsistent.

Replay and emulator state are not serialized. Any future checkpoint resume is therefore a recorded warm restart, not an exact continuation, and cannot support a continuous-run claim.

## Historical evidence

`evidence/` contains sanitized, derived summaries from one local one-million-transition Pong run. The registry imports these records idempotently but does not include the historical checkpoint bytes, so historical playback is intentionally unavailable.

The ten-episode greedy evaluation averaged `-5.2` (population SD `7.5472`) versus `-20.2` (population SD `0.7483`) for the documented random policy. This is descriptive evidence for one training seed and one local evaluation protocol. It is not evidence of convergence, robustness, human-level performance, or general Atari competence. See [Limitations](docs/LIMITATIONS.md) and the [portfolio case study](docs/PORTFOLIO_CASE_STUDY.md).

## Advanced engine commands

These commands call the DQN engine directly. They are useful for algorithm work, but they do **not** create the canonical job/registry/playback envelope. Use `arcade-rl run` for a portfolio-demonstrable product run.

```bash
uv run arcade-rl-preflight --config configs/pong_smoke.toml
uv run arcade-rl-train \
  --config configs/pong_smoke.toml \
  --run-dir data/runs/direct-smoke \
  --device cpu \
  --max-steps 256
uv run arcade-rl-evaluate \
  --config configs/pong_smoke.toml \
  --checkpoint data/runs/direct-smoke/checkpoint.pt \
  --episodes 2 \
  --seed 1000 \
  --device cpu \
  --output data/runs/direct-smoke/evaluation.json
```

## CPU container

```bash
docker compose up --build --detach
curl --fail http://127.0.0.1:8000/api/health
docker compose down
```

The local image uses a digest-pinned Python `3.13.15` slim base and pinned `uv 0.11.18`, runs as UID `10001`, exposes the service only through the Compose loopback mapping, uses a read-only root filesystem, drops all Linux capabilities, enables `no-new-privileges`, and persists `/app/data` in a named volume. Host MPS acceleration is not available inside this CPU image.

Local macOS development uses Python `3.13.12`, hosted CI uses uv-managed Linux Python `3.13.13`, and the CPU container uses Python `3.13.15`. Repeated results are descriptive and do not imply bit-for-bit identity across operating systems, devices, or Python builds.

## Verification

The local CI-equivalent sequence is:

```bash
uv sync --all-groups --frozen
uv run pytest tests/test_public_boundary.py -q
uv run pytest -m 'not integration' -q
uv run pytest tests/test_pixel_catch.py -q
uv run pytest -m integration -q
uv run ruff check src tests
uv run ruff format --check src tests
node --check src/arcade_rl/web/static/app.js
uv build
```

The consolidated local gate passed on 2026-08-30: 265 tests with zero warnings, 90 public-boundary checks, Ruff lint and format, dashboard JavaScript syntax, gitleaks, and the `0.2.0` wheel/source build. Browser checks covered `1440`, `390`, and `320` pixel widths with no horizontal overflow, visible keyboard focus, controls of at least `44` pixels, real comparison data, and real PixelCatch playback. The exact-current rebuilt 303 MB CPU container passed health, UID/restriction checks, a real PixelCatch pipeline, registered ten-seed checkpoint evaluation, genuine playback, and registry persistence across restart. Hosted release-commit [GitHub Actions run 33323111259](https://github.com/NavidBroumandfar/arcade-rl-studio/actions/runs/33323111259) passed locked setup, boundary, non-integration, PixelCatch, real Pong/ALE integration, lint, format, JavaScript, and package-build gates.

## Public boundary

Do not add private source documents, personal identifiers, ROMs, copyrighted game assets, secrets, local caches, registry databases, run logs, playback frames, or model binaries. Runtime artifacts stay ignored under `data/`; derived public evidence must retain its protocol, hashes, provenance, and limitations. See [Security](SECURITY.md).

## Documentation

- [Product audit](docs/PRODUCT_AUDIT.md)
- [Product vision](docs/VISION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Decision log](docs/DECISIONS.md)
- [Roadmap and acceptance gates](docs/ROADMAP.md)
- [Current evidence status](docs/STATUS.md)
- [Limitations](docs/LIMITATIONS.md)
- [Portfolio case study](docs/PORTFOLIO_CASE_STUDY.md)

The authorized Git/GitHub source release workflow is complete. Deployment, credential exposure, production mutation, purchases, package-registry publication, and publication of model binaries remain unauthorized.
