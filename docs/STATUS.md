# ArcadeRL Studio Status

**Snapshot:** 2026-08-30
**Product state:** locally demonstrable v0.2 engineering gate and independent no-blocker release review passed
**Repository:** `/Users/navidbr/Projects/ai-systems/arcade-rl-studio`
**Git:** public `main` at <https://github.com/NavidBroumandfar/arcade-rl-studio>; [`v0.2.0`](https://github.com/NavidBroumandfar/arcade-rl-studio/releases/tag/v0.2.0) is a published source release from green commit `542c5bc`

## Verified product workflow

The canonical command is:

```bash
uv run arcade-rl run --profile smoke_pipeline
```

It starts one allowlisted worker subprocess and produces a registry-linked 256-transition training result, checkpoint/model, one-episode epsilon-`0` evaluation, validated metric events, playback manifest, and 24 genuine `160 x 210` PNG frames. Files land under ignored `data/{jobs,models,runs}` and records land transactionally in `data/arcade_rl.sqlite3`.

`uv run arcade-rl serve --host 127.0.0.1 --port 8000` serves the FastAPI API and vanilla dashboard. Browser verification covered create, poll, cancel, run selection, real charts, evaluation/provenance, real playback, missing-checkpoint/error states, a `1440`-pixel desktop viewport, and a `390`-pixel mobile viewport. No horizontal overflow was found; keyboard focus, labels, contrast, chart text alternatives, and `44`-pixel controls were checked.

The closed v0.2 allowlist contains six profiles. Two additions deepen the product:

- `checkpoint_evaluate --checkpoint-id <id>` runs one registered checkpoint on CPU with epsilon `0` and explicit seeds `1000..1009`, then registers the raw episodes, reconciled population aggregates, and one immutable evaluation artifact.
- `pixel_catch_pipeline` runs the seeded, dependency-free `ArcadeRL/PixelCatch-v0` task through the same DQN/image train, checkpoint, evaluation, registry, and genuine-playback lifecycle.

The API/dashboard can compare two explicit checkpoint evaluation IDs. It calculates deltas only when the environment, config digest, evaluator source digest, reward semantics, and ordered seeds match. The response retains both registry records and caveats; it does not select a winner, calculate significance, or establish training stability.

## Evidence ledger

| Gate | Current evidence |
|---|---|
| Repository boundary | Source unchanged; destination is an independent public Git repository; source Git/runtime/private material excluded |
| Public scan | Automated path/type/size/token scan passes across every unignored public candidate |
| Install and package | Frozen uv setup passes; wheel and source distribution build successfully |
| Tests and lint | 265 tests pass with zero warnings; 90 public-boundary checks, Ruff lint/format, JavaScript syntax, gitleaks, and wheel/sdist build pass |
| Registry | Strict schemas, immutable records, state transitions, profile completion gates, config/source/runtime/artifact hashes |
| Reliability | Atomic files, transactional final ingestion, single-run lock, PID identity, stale reconciliation, corrupt-state failure, cancellation |
| API | Health, run/detail/metrics, job create/poll/cancel, checkpoints/models, evaluations, comparison, and playback routes verified |
| Dashboard | Real records, metrics, fixed checkpoint evaluation, and descriptive comparison; responsive, keyboard, focus, contrast, error, empty, and gated states verified |
| Playback | Registered local checkpoint yields 24 genuine frames; imported checkpoint without bytes is gated |
| Docker | Rebuilt 303 MB image; digest-pinned Python `3.13.15` slim base and pinned `uv 0.11.18`; UID `10001`; read-only/drop-cap/no-new-privileges; real PixelCatch pipeline and restart persistence pass |
| Dependency hygiene | Starlette tests use `httpx2` without the prior compatibility warning; SQLite connections close without leaked resource warnings |
| Runtime matrix | Local macOS uses Python `3.13.12`; hosted CI uses uv-managed Linux Python `3.13.13`; the container uses Linux Python `3.13.15`; no cross-platform bit identity is claimed |
| CI | Release-commit run [33323111259](https://github.com/NavidBroumandfar/arcade-rl-studio/actions/runs/33323111259) passed boundary, non-integration, PixelCatch, real Pong/ALE integration, lint, format, JavaScript, and build with pinned inputs |

## Imported learning evidence

The historical evidence is registered from `evidence/manifest.json`; reports and dashboard records resolve the same IDs/hashes rather than duplicating claims manually.

- Baseline: `ALE/Pong-v5`, action repeat `4`, four-frame stack, `84`-pixel preprocessing, up to `30` no-ops, repeat-action probability `0`, no life-loss terminal, clipped training reward, seed `42`, and `1,000,000` transitions.
- Training: `245,001` finite updates, `593` episodes, first-ten return `-20.0`, last-ten `-5.3`, last-fifty `-9.42`, final epsilon `0.1`, and no resume boundary in that run.
- Random policy: mean `-20.2`, population SD `0.7483`, range `-21..-19`, ten terminated and zero truncated episodes.
- Final greedy evaluation: mean `-5.2`, population SD `7.5472`, range `-11..9`, total `-52`, mean length `3039.1`, ten terminated and zero truncated episodes, base seed `1000`.

This is descriptive evidence from one local training seed and one evaluation sequence. It establishes neither convergence nor robustness, human-level performance, or general Atari competence. The historical checkpoint digest is retained, but its bytes are unavailable in the public project; playback is possible only for locally generated registered checkpoints.

## Verification distinction

The bounded Pong and PixelCatch pipelines prove local product paths, not learning quality. The historical million-transition Pong record supplies the only learning evidence and retains its single-training-seed caveat. Repeating evaluation seeds for one checkpoint does not create multiple training seeds or establish stability. Replay and emulator state are not serialized; any resume must be labeled a discontinuous warm restart and cannot support a continuous-run claim.

The consolidated local suite and browser/container confirmation passed on 2026-08-30. The independent v0.2 product, UX, reliability, privacy, security, provenance, and release review then issued a binary GO with no blocking findings. The public repository, release-commit hosted CI, `v0.2.0` tag, and GitHub source release are verified.

## Explicit non-actions

The public repository, commits, push, hosted CI, `v0.2.0` tag, and source release are complete under Navid's authorization. No deployment, credential exposure, production mutation, purchase, hosted service, package-registry publication, public checkpoint, or model-binary publication has been performed or authorized.
