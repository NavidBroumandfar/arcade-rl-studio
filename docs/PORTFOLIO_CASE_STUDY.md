# Portfolio Case Study: ArcadeRL Studio

**Status:** factual v0.2 case study; independent no-blocker release gate, public repository, and hosted CI passed.
**Evidence boundary:** sanitized `evidence/` records plus locally verified runtime, evaluation, comparison, smoke, browser, package, and container checks.

## Problem

An RL experiment often ends as a script, a checkpoint on one machine, and a chart whose origin is difficult to reconstruct. That makes results hard to reproduce, explain, or trust. ArcadeRL Studio treats the lifecycle as the product: what was configured, what process ran, which bytes were produced, how the policy was evaluated, what a user can inspect, and what the result does not prove.

## Starting point

The reusable engine is an inspectable DQN for Atari Pong: explicit preprocessing and frame stacking, a convolutional Q-network and target network, uniform replay, epsilon-greedy exploration, Huber TD loss, checkpointing, and epsilon-`0` evaluation.

The verified historical protocol used `ALE/Pong-v5`; action repeat `4`; frame stack `4`; `84`-pixel observations; up to `30` reset no-ops; repeat-action probability `0`; no life-loss terminal; clipped training reward; seed `42`; `1,000,000` transitions; learning start `20,000`; train frequency `4`; batch size `32`; gamma `0.99`; learning rate `0.0001`; replay capacity `50,000`; target sync `10,000`; and epsilon `1.0` to `0.1` over `250,000` transitions. Final evaluation was greedy across ten explicit seeds beginning at `1000`.

## Product engineering

ArcadeRL Studio adds:

- strict named profiles and one subprocess per run;
- a single-run lock, persisted PID/command/exit/log state, cancellation, and stale-worker reconciliation;
- transactional SQLite records for runs, checkpoints, models, evaluations, artifacts, and transitions;
- normalized config, source, runtime, seed, device, command, state-component, and SHA-256 evidence;
- fail-closed checkpoint, metrics, evaluation, resume, completion, and artifact validation;
- a FastAPI API and dependency-free dashboard for create/poll/cancel, metrics, evaluation, provenance, and playback;
- fixed CPU, epsilon-`0` checkpoint evaluation over explicit seeds `1000..1009`, stored as raw episodes plus one immutable artifact;
- registry-backed comparison that withholds deltas on protocol mismatch and makes no winner or significance claim;
- a dependency-free PixelCatch environment that reuses the DQN/image lifecycle and genuine frame playback;
- genuine registered-checkpoint rollout capture rather than a fake animation;
- public-boundary tests, locked packaging, CI-ready configuration, and a restricted CPU container.

SQLite plus filesystem artifacts is a deliberate one-user design. A local product gains queryability and immutable byte identity without adding Redis, Celery, Postgres, object storage, or a separate frontend build.

## Measured learning evidence

The continuous historical run completed `1,000,000` transitions, `245,001` finite updates, and `593` episodes with no resume boundary. Its first-ten mean return was `-20.0`, last-ten `-5.3`, last-fifty `-9.42`, and final epsilon `0.1`.

The final ten-episode greedy evaluation produced:

- mean reward `-5.2`;
- population SD `7.5472`;
- range `-11..9`;
- total reward `-52`;
- mean episode length `3039.1`;
- ten terminated and zero truncated episodes.

The seeded random-policy record produced mean `-20.2`, population SD `0.7483`, range `-21..-19`, and ten terminated/zero truncated episodes.

These values are loaded from manifest-linked evidence and recomputed from raw episode records where applicable. The correct interpretation is narrow: this one local training seed produced a better descriptive result than the documented random policy under one explicit protocol. It does not demonstrate convergence, stability, statistical significance, human-level Pong, or general Atari performance. The 50k timeout-dominated and 250k warm-restart diagnostics are not learning-improvement claims.

v0.2 can re-evaluate a registered checkpoint across the same ordered ten episode seeds and compare two registry records when their protocols match. That is a reproducible evaluation workflow, not multiple independent training seeds. The UI reports raw evidence, population SD, warnings, and descriptive deltas; it does not rank models or infer statistical superiority.

## Verified product demonstration

The canonical command `uv run arcade-rl run --profile smoke_pipeline` completes a 256-transition verification run and registers its real metrics, checkpoint/model, one-episode greedy evaluation, and 24 `160 x 210` `rgb_array` PNG frames. The dashboard can start, poll, select, and cancel jobs; show actual step metrics and provenance; and play those registered frames. Imported historical evidence remains visible, while its missing checkpoint bytes produce an explicit unavailable state.

`uv run arcade-rl run --profile pixel_catch_pipeline` carries the seeded `ArcadeRL/PixelCatch-v0` task through the same train, checkpoint, evaluation, registry, and playback path with no asset or emulator dependency. This is evidence that the environment orchestration seam is real. Because it deliberately retains DQN and the stacked-image contract, it is not evidence of algorithm extensibility or broad environment support.

Browser QA covered `1440`-pixel desktop and `390`-pixel mobile layouts, no horizontal overflow, keyboard/focus behavior, labels, contrast, minimum `44`-pixel controls, chart text alternatives, and broken/missing playback states.

The local CPU container uses a digest-pinned Python `3.13.15` slim base and pinned `uv 0.11.18`, runs as UID `10001`, uses a read-only root filesystem, drops all capabilities, enables `no-new-privileges`, binds through Compose loopback, passes health, completes a real pipeline, and preserves data in its volume. Local macOS development uses Python `3.13.12`; no bit-for-bit cross-platform equivalence is claimed.

## Reliability decisions

The registry is the lifecycle truth; files alone do not imply success. Profile-specific completion gates require the evidence each operation should produce. Artifacts are atomically placed and hash-verified. Evaluations require explicit seeds, raw episodes, epsilon `0` for checkpoint policy, reconciled population statistics, and terminal/truncation counts. PID identity and corrupt-state tests ensure a vanished or unrelated process is not reported as a valid run.

Resume remains intentionally conservative. Checkpoints do not serialize replay or emulator state, so a resume must record a parent digest and boundary as a discontinuous warm restart and cannot inherit a continuous learning claim.

## What this demonstrates

- an actual RL engine wrapped in a coherent product lifecycle;
- reproducible configuration and bounded execution;
- trustworthy artifact identity and evaluation provenance;
- fixed-protocol, registry-backed descriptive comparison without overclaiming;
- a second environment using the same DQN/image product lifecycle;
- cancellation, interruption, recovery, and negative-path engineering;
- a usable local API/dashboard and genuine inference playback;
- pragmatic single-repository architecture and container operation;
- evidence reporting that keeps uncertainty and limitations visible.

## Release boundary

The consolidated v0.2 local gate passes: 265 zero-warning tests, 90 public-boundary checks, lint/format/JavaScript, gitleaks, package build, responsive browser checks, and an exact-current restricted 303 MB container with a real PixelCatch pipeline, registered ten-seed checkpoint evaluation, genuine playback, and restart persistence. An independent v0.2 product, UX, reliability, privacy, security, provenance, and release review issued a binary GO with no blocking findings. Release-commit GitHub Actions run [33323111259](https://github.com/NavidBroumandfar/arcade-rl-studio/actions/runs/33323111259) passed the pinned workflow, including real Pong/ALE integration. The public repository is <https://github.com/NavidBroumandfar/arcade-rl-studio>, and [`v0.2.0`](https://github.com/NavidBroumandfar/arcade-rl-studio/releases/tag/v0.2.0) is published as a source release from green commit `542c5bc`. No deployment, remote model hosting, package-registry publication, public checkpoint, production operation, or publication of model binaries is implied by this case study.
