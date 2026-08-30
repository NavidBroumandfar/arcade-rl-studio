# ArcadeRL Studio Vision

**Status:** living product direction
**Reviewed:** 2026-08-30

## Purpose

ArcadeRL Studio makes reinforcement-learning experiments understandable, reproducible, and demonstrable. It turns a training configuration into an inspectable lifecycle: bounded execution, immutable evidence, evaluation, model identity, and genuine policy playback.

Pong with DQN is the learning-evidence implementation. PixelCatch is a small, seeded, dependency-free second environment using the same DQN and image lifecycle. The product is the trustworthy experiment workflow around those implementations, not a claim of broad environment or algorithm support.

## Primary user

The initial user is an applied-AI engineer who wants to train and evaluate a local RL agent, understand exactly what produced a result, recover honestly from interruption, and demonstrate the system without assembling a separate queue, database server, frontend toolchain, or tracking service.

## Product promise

A completed ArcadeRL Studio run should answer five questions without guesswork:

1. What configuration, source tree, runtime, device, environment, and seeds ran?
2. What process state and lifecycle transitions occurred?
3. Which checkpoint, metrics, evaluation records, and playback bytes belong to the run?
4. Do their recorded identities, sizes, and hashes still agree?
5. What does the evidence support, and what does it not support?

## Product principles

- **Evidence before claims.** Results resolve immutable registry records and raw evaluation data.
- **Truthful states.** Missing, failed, interrupted, imported, and warm-restarted states remain visible.
- **Local first.** One inspectable Python product remains the default until scale evidence justifies more infrastructure.
- **Bounded execution.** Named profiles and explicit resource limits take precedence over arbitrary commands.
- **Extensibility must be demonstrated.** Protocol seams are useful, but support is claimed only after another backend passes the same lifecycle gates.
- **Usability is part of correctness.** A user must be able to run, inspect, cancel, evaluate, and play back a registered policy through the product experience.

## Product horizons

### Current — v0.2 local release gate

The local product carries Pong and PixelCatch through subprocess execution, SQLite provenance, immutable artifacts, API/dashboard inspection, cancellation and recovery, and genuine checkpoint playback. A fixed checkpoint-evaluation profile records epsilon-`0` CPU episodes for seeds `1000..1009`; the dashboard compares only registry-backed, protocol-matched evidence and makes no winner or inferential claim.

The consolidated local engineering suite, independent v0.2 no-blocker review, public repository, hosted CI, and `v0.2.0` source release pass. The next product evidence should address a deliberately selected scientific or extensibility gap, not inflate the completed release with unsupported claims.

### Next — evidence, only when justified

- collect multiple independent training seeds before making any stability claim;
- add a second algorithm only when it can pass the same provenance, evaluation, registry, and inference gates;
- broaden comparison only when local use identifies a concrete decision it must support.

### Later

- exact continuation only after replay and emulator state serialization is implemented and verified;
- optional authenticated remote operation only after a separate threat model and resource-isolation design;
- parallel or distributed execution only after a measured local capacity constraint;
- production deployment only after explicit authorization and operational design.

## Success measures

- A clean local checkout can complete the documented smoke workflow and reproduce its registry-backed API/dashboard evidence.
- Every completed run passes profile-specific provenance and artifact-integrity gates.
- Fixed-seed checkpoint evaluation reports raw episodes, explicit seeds, population statistics, and checkpoint/config identity without manual report values.
- Comparison withholds deltas when protocols differ and never turns repeated episodes for one checkpoint into a training-stability claim.
- A second environment passes the same run, evaluation, registry, and playback contract before environment extensibility is claimed; algorithm extensibility requires a second algorithm.
- A public release is claimed only after an authorized commit, hosted CI, a clean public-boundary scan, and release documentation agree.

## Non-goals

ArcadeRL Studio is not currently a distributed trainer, public model host, multi-user MLOps platform, plugin marketplace, or claim of human-level or general Atari performance.
