# Security and Public Boundary

**Scope:** single-user, local v0.2 operation of ArcadeRL Studio.
**Posture:** local controls verified; internet exposure and production use are unsupported.

## Trust model

ArcadeRL Studio has no authentication, authorization, tenancy, or remote execution boundary. The supported host is `127.0.0.1`, and trusted-host validation rejects unexpected host headers. Do not bind the service to a shared or public interface.

The container listens on `0.0.0.0` only inside its private network namespace; Compose maps it to `127.0.0.1:8000` on the host. That mapping is the supported container boundary.

## Verified local controls

| Threat | Control and evidence |
|---|---|
| Arbitrary command execution | The API accepts only six closed profiles: `preflight`, `random_evaluate`, `smoke_train`, `smoke_pipeline`, `pixel_catch_pipeline`, and `checkpoint_evaluate`. The last accepts only one validated registered checkpoint ID; unknown keys and runtime overrides are rejected. |
| Filesystem escape | Run IDs and project-relative artifact paths are validated before use; registered playback resolves beneath the configured project root and verifies bytes. |
| Concurrent or partial state | A single-run lock protects the worker slot; state and artifacts use temporary siblings plus atomic replacement; final registry ingestion is transactional. |
| Orphaned or reused worker PID | PID identity is checked against the exact persisted worker arguments and run ID after normalizing the platform's Python launcher path; stale jobs become `interrupted`; malformed state fails closed instead of disappearing. |
| Artifact substitution | Checkpoint, evaluation, metrics, manifest, and frame paths, sizes, and SHA-256 values are verified before immutable registration or serving. Comparison resolves its evaluation/checkpoint/run/artifact records from the registry rather than accepting report values. |
| Invalid completion claims | Profile-specific completion gates require their real artifacts; configuration/checkpoint agreement, evaluation aggregates, terminal flags, finite losses, counters, and resume boundaries are validated. |
| Private-material leakage | The public-boundary suite rejects prohibited paths, binary/archive/model types, oversized files, private tokens, and restricted-origin framing across tracked public bytes. |
| Network exposure | Loopback is the application default, host headers are constrained, and Compose publishes only on loopback. There is deliberately no auth fallback. |
| Container privilege escalation | The verified image runs as UID `10001` with a read-only root filesystem, all capabilities dropped, `no-new-privileges`, a bounded `/tmp`, and one writable data volume. |
| Unbounded workloads | The product API exposes fixed, bounded profiles and only one local worker. Checkpoint evaluation fixes CPU, epsilon `0`, ten seeds, and episode count. It does not accept uploaded code or arbitrary step/episode/frame values. |

Tests cover state transitions, path and hash mismatch rejection, immutable records, completion evidence, warm-restart boundaries, stale/corrupt job state, PID reuse, API payload rejection, trusted hosts, and playback gating. These controls reduce local accidental misuse; they do not turn the application into a multi-user security boundary.

## Public-safe repository boundary

Never commit or publish:

- private source documents or personal identifiers;
- ROMs, copyrighted game assets, private datasets, or downloaded model binaries;
- secrets, API keys, credentials, tokens, cookies, local environment files, or personal logs;
- virtual environments, caches, registry databases, worker logs, checkpoints, or generated frames.

Sanitized historical evidence may be tracked only with source/config/runtime identity, evaluation protocol, hashes, and limitations. A hash identifies bytes; it does not make private content safe.

Runtime records can reveal host paths, timestamps, platform details, and device information. Keep `data/` private and ignored. Review selected artifacts separately before sharing them.

## Checkpoint and playback handling

PyTorch checkpoint loading is trusted-local only. Do not load an untrusted checkpoint supplied by another person or downloaded from an unknown source. The API resolves checkpoints by registry ID, not an arbitrary request path.

Playback is generated only from a registered, verified checkpoint and bounded `rgb_array` rollout. This applies to Pong and the asset-free PixelCatch environment. The historical imported checkpoint bytes are unavailable; the corresponding playback route must remain a truthful gated/error state rather than simulating output.

## Container boundary

The CPU-only Docker/Compose path uses a digest-pinned Python `3.13.15` slim base and pinned `uv 0.11.18`. It has passed local image build, healthcheck, non-root identity, read-only/capability restrictions, real `smoke_pipeline`, and named-volume persistence checks. The image includes application source, configuration, and sanitized evidence only. It does not include external services, credentials, ROM files, or host MPS support.

## Reporting a concern

Stop the affected local run, preserve its terminal/error record, and record the relevant route, profile, and artifact ID without including secrets. The authorized Git/GitHub source release workflow is complete. Deployment, credential exposure, production mutation, purchases, package-registry publication, and publication of model binaries remain unauthorized.
