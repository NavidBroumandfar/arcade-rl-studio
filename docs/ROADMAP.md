# ArcadeRL Studio Roadmap

**North star:** a locally runnable RL product that takes a named experiment from configuration to verified run, immutable checkpoint, evaluation, metrics, and real inference playback.
**Snapshot:** 2026-08-30. Checks below are evidence labels, not file-presence claims. Product intent is defined in [VISION.md](VISION.md), and consequential choices are recorded in [DECISIONS.md](DECISIONS.md).

## Now / Next / Later

### Now — v0.2 local release gate and authorized GitHub source release

| Outcome | Status | Acceptance evidence | Dependency |
|---|---|---|---|
| Reconcile vision, decisions, roadmap, architecture, audit, and status | **Done** | Documents agree on the v0.2 boundary and release evidence | None |
| Keep the locked development toolchain current | **Done** | Ruff `0.16.5`, lock check, lint, tests, and build pass | None |
| Pin container and CI build inputs | **Done** | Python base digest, `uv`, CI actions, and Linux Python version are explicit | Revisit upstream pins deliberately |
| Remove test-client and leaked-connection warnings | **Done** | `httpx2` removes the Starlette compatibility warning; SQLite resources close explicitly | None |
| Run the consolidated local v0.2 engineering gate | **Done** | 265 zero-warning tests, 90 boundary checks, lint, format, JavaScript, build, browser, gitleaks, and restricted container pass | None |
| Independent v0.2 release review | **Done** | Binary GO; no blocking product, UX, reliability, privacy, security, provenance, or release finding | Local engineering gate |
| Establish the public GitHub repository and hosted CI evidence | **Done** | Public `main` and hosted CI run 33322950552 pass | Final local gate |
| Publish the `v0.2.0` source tag/release | **Authorized; pending** | Release commit passes hosted CI, tag resolves to it, and GitHub source release is public | Hosted release-commit CI |

### Completed locally for v0.2 — subject to the final release gate

| Outcome | Status | Acceptance evidence | Dependency |
|---|---|---|---|
| Fixed-seed registered checkpoint evaluation | **Done locally** | CPU, epsilon `0`, seeds `1000..1009`, raw records, population aggregates, target hashes, immutable evaluation artifact | Final suite |
| Descriptive comparison experience | **Done locally** | Dashboard/API resolve registry records, require protocol matches for deltas, and show uncertainty/caveats without winner or significance claims | Final browser/API review |
| Runtime reproducibility boundary | **Done locally** | Local macOS `3.13.12`, hosted CI Linux `3.13.13`, and container Linux `3.13.15` are explicit; no cross-platform bit identity claim | Final container gate |
| Second environment proof | **Done locally** | PixelCatch passes the named DQN/image run, registry, evaluation, and real playback lifecycle | Final integration gate |

### Later — evidence-led expansion

| Outcome | Status | Acceptance evidence | Dependency |
|---|---|---|---|
| Multiple independent training seeds | **Deliberately deferred** | Training-seed matrix and uncertainty support a stability claim | Compute budget and explicit evidence goal |
| Second algorithm | **Deliberately deferred** | Another algorithm passes the same provenance, evaluation, registry, and inference gates | Concrete product need |
| Exact checkpoint continuation | **Deliberately deferred** | Replay and emulator state serialize, restore, and pass equivalence tests | Engine/schema design |
| Authenticated remote operation | **Deliberately deferred** | Threat model, isolation, quotas, auth, backup, monitoring, and rollback pass review | Explicit product need and authorization |
| Parallel or distributed execution | **Deliberately deferred** | Measured local workload justifies coordination infrastructure | Proven capacity constraint |
| Production deployment | **Deliberately deferred** | Deployment authority, operations, monitoring, backup, rollback, and incident response pass review | Explicit authorization |

## v0.2 evidence gates

- [x] `checkpoint_evaluate` accepts one registered checkpoint ID and owns a fixed ten-seed CPU protocol.
- [x] Evaluation completion requires raw episodes, reconciled aggregates, target/config/source provenance, and one immutable JSON artifact.
- [x] Comparison resolves evaluation, checkpoint, training/evaluation run, and artifact records from the registry.
- [x] Protocol mismatch is visible and suppresses deltas; runtime/device differences remain warnings.
- [x] The dashboard comparison makes no winner, significance, confidence, or training-stability claim.
- [x] `pixel_catch_pipeline` proves the environment seam with real image observations and playback while retaining DQN.
- [x] Container base/uv and CI actions/runtime are pinned; local/container Python differences are explicit.
- [x] The prior TestClient compatibility warning and SQLite resource leaks are closed.
- [x] Consolidated local suite and browser/container verification pass together.
- [x] Independent v0.2 no-blocker review passes.
- [x] Authorized first commit, GitHub push, and hosted CI complete; documentation records actual evidence.

## v0.1 evidence archive

## Loop 0 — Boundary and product contract

**Status: verified locally.**

- [x] Source verified and unchanged; destination independent, unborn, and without a remote.
- [x] Curated copy excludes private material, local environments, caches, large runs/checkpoints, and source Git state.
- [x] Sanitized evidence retains configuration, runtime/source identity, protocol, hashes, and limitations.
- [x] Automated byte-level public-boundary scan passes.
- [x] README, security posture, architecture, roadmap, limitations, and case study agree.

## Loop 1 — Reproducible engine workflow

**Status: verified locally.**

- [x] `uv sync --all-groups --frozen` and wheel/sdist build pass.
- [x] Preflight records dependencies, resolved device, action space, and observation contract.
- [x] Named smoke profiles exercise bounded training, checkpoint load, random evaluation, and greedy evaluation.
- [x] The then-current non-integration and four ALE integration tests passed.
- [x] The 256-transition smoke result is labeled verification-only, never a learning claim.

## Loop 2 — Registry and provenance

**Status: verified locally.**

- [x] Runs, checkpoints, models, evaluations, artifacts, and transitions use stable IDs and strict schema versioning.
- [x] Config/source/runtime digests, seed, device, environment/preprocessing/reward contracts, commands, and UTC timestamps are stored.
- [x] Files are atomically placed; final ingestion is transactional; one run lock guards writers.
- [x] Paths, sizes, SHA-256, checkpoint metadata, metrics, raw episodes, and aggregates fail closed on mismatch.
- [x] Resume requires parent digest/boundary and is marked a discontinuous warm restart.
- [x] Imported evidence is idempotent; its unavailable checkpoint remains unavailable.

## Loop 3 — Jobs and local API

**Status: verified locally.**

- [x] The v0.2 allowlist contains six named bounded profiles; arbitrary commands and payload overrides remain rejected.
- [x] One subprocess owns a run; PID, command identity, exit code, stdout/stderr, state, and reason persist.
- [x] Create, poll, complete, fail, cancel, and interrupt paths are visible.
- [x] Startup reconciles stale workers and fails closed on corrupt state or PID reuse.
- [x] Health, run list/detail/metrics, job lifecycle, checkpoint/model, evaluation, and playback routes have tests.
- [x] v0.2 adds fixed checkpoint evaluation and protocol-matched comparison routes without general command execution.
- [x] Loopback is the default; trusted-host validation protects the no-auth local boundary.

## Loop 4 — Dashboard and real playback

**Status: verified locally.**

- [x] Dashboard renders actual run state, metrics, evaluation, checkpoint/model, and provenance records.
- [x] v0.2 adds registry-backed evaluation comparison with explicit matched/mismatched/error states.
- [x] A user can create, poll, select, and cancel a run without leaving the dashboard.
- [x] Failure, interruption, empty, loading, and unavailable-checkpoint states are truthful.
- [x] Greedy inference stores and serves 24 genuine `160 x 210` `rgb_array` frames.
- [x] Desktop `1440` and mobile `390` browser checks pass with no horizontal overflow.
- [x] Keyboard focus, labels, `44`-pixel controls, contrast, chart summary, and playback errors were reviewed.

## Loop 5 — Packaging, container, and CI readiness

**Status: verified locally and in hosted CI.**

- [x] Wheel and source distribution build from the locked project.
- [x] Rebuilt CPU image is approximately 303 MB and uses PyTorch `2.13.0+cpu`.
- [x] Container runs as UID `10001`, read-only, capability-dropped, `no-new-privileges`, and healthy.
- [x] Compose binds on loopback, uses one service and one persistent data volume, and adds no external service.
- [x] Real container Pong and PixelCatch pipeline evidence exists; the v0.2 PixelCatch run and data persistence across restart pass.
- [x] CI workflow covers frozen setup, public boundary, non-integration tests, conditional ALE integration, Ruff, and build.
- [x] v0.2 pins workflow actions/runtime and adds PixelCatch, format, and JavaScript gates.
- [x] CI-equivalent commands and the consolidated v0.2 local gate pass.
- [x] Hosted CI passes locked setup, boundary, non-integration, PixelCatch, Pong/ALE integration, lint, format, JavaScript, and build gates.

## Loop 6 — Portfolio and independent gate

**Status: independent local v0.1 quality gate passed on 2026-08-22.**

- [x] Case study uses measured values resolved from sanitized evidence rather than hand-entered dashboard values.
- [x] Single-seed/local-protocol claims and imported-checkpoint unavailability remain explicit.
- [x] Browser workflow, responsive/accessibility checks, reliability tests, and container evidence are recorded.
- [x] No placeholder playback, unsupported generalization, or production claim remains.
- [x] Independent product, UX, reliability, privacy, security, and release review found no blocking issue for the local v0.1 gate.

## Authority boundary

Navid has authorized the final-gated first commit, public GitHub repository, push, hosted CI, and source release. Deployment, credential exposure, production mutation, purchases, and publication of model binaries remain outside this roadmap without separate explicit approval.
