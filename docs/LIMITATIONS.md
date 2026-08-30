# ArcadeRL Studio Limitations

These limits are part of the product evidence and must remain visible in demonstrations and portfolio claims.

## Learning evidence

- The imported result is one local one-million-transition run with training seed `42` and one explicit ten-episode evaluation seed sequence beginning at `1000`.
- The seeded random-policy comparison is descriptive. It is not a paired experiment, confidence interval, significance test, or general benchmark.
- The v0.2 checkpoint comparison is also descriptive. Deltas appear only for matching environment/config/source/reward/seed protocols; it does not select a winner or estimate inferential uncertainty.
- Repeating evaluation seeds for one or more checkpoints does not create independent training seeds and cannot establish learning stability.
- The evidence does not establish convergence, stability across seeds, robustness, human-level play, or competence on other games.
- The 50k run was timeout-dominated and the 250k case crossed a warm-restart boundary. They are diagnostic records, never improvement claims.
- Loss and return curves do not prove policy quality. A result must remain linked to its exact run, checkpoint, seeds, environment protocol, and artifact hashes.
- Historical evidence predates a commit-backed source revision. Its manifest retains explicit unborn/dirty source identity rather than implying a clean commit.

## Smoke verification

- The 256-transition `smoke_pipeline` checks the full train-to-playback path; it is too short to make a learning claim.
- Its one greedy evaluation episode verifies episode capture and aggregate reconciliation, not policy quality.
- Its 24 frames are genuine checkpoint inference output, but they are a bounded pipeline artifact rather than evidence of successful play.
- `pixel_catch_pipeline` is likewise a 256-transition lifecycle check. PixelCatch's synthetic rewards and frames prove environment integration, not learned competence or transfer to Pong.

## Training and checkpoint behavior

- DQN is the only implemented algorithm. Pong and PixelCatch are the two implemented environments; PixelCatch proves the environment seam, not general game support or algorithm extensibility.
- Checkpoints capture model, target, optimizer, and RNG state. Replay contents and emulator state are not serialized.
- Resume is therefore a discontinuous warm restart that must name the parent digest and boundary. It is not bit-for-bit continuation and is barred from continuous-run claims.
- PyTorch checkpoint loading is trusted-local only; untrusted model files must not be loaded.
- CPU, MPS, and CUDA can differ in runtime and numerical behavior. A CPU smoke pass does not prove equivalence to a host-MPS run.
- Local macOS development uses Python `3.13.12`, hosted CI uses uv-managed Linux Python `3.13.13`, and the container uses Linux Python `3.13.15`. Locked dependencies and pinned build inputs do not imply bit-for-bit cross-platform identity.
- Full Pong training is compute-intensive and depends on the installed ALE/PyTorch stack.

## Artifact availability and provenance

- The public repository does not contain model binaries. The imported historical checkpoint identity and hash are recorded, but its bytes are unavailable.
- Historical playback is therefore truthfully gated. Only a locally generated, registered, verified checkpoint can produce playback.
- Mutable databases, runs, logs, checkpoints, evaluations, and frames stay under ignored `data/`; a clean clone begins without local model bytes.
- Sanitized JSON/CSV/SVG files are imported evidence, not a live runtime snapshot. Registry reports resolve their IDs and hashes rather than re-entering selected values.
- SHA-256 supports byte identity, not privacy, trust in an unknown source, or proof of scientific validity.

## Product and security scope

- v0.2 is single-user, single-worker, local-only, and no-auth. It is not a production MLOps platform.
- Binding outside loopback exposes an unauthenticated control plane and is unsupported for public use.
- The API accepts only six fixed named profiles; it is not a general job runner and does not accept arbitrary commands, files, devices, or resource overrides. `checkpoint_evaluate` accepts only a registered checkpoint ID and owns all evaluation settings.
- SQLite is appropriate for one local writer, not concurrent multi-host workers.
- Docker is CPU-only. Host MPS acceleration is unavailable inside the verified container.
- The container and local service have no remote storage, backup service, account recovery, tenancy, quota, or operational monitoring.

## Release and CI scope

- Wheel/sdist, local CI-equivalent commands, and the Docker workflow pass locally.
- `.github/workflows/ci.yml` is configured and pinned, but no hosted CI run exists at this snapshot because the authorized first push has not occurred.
- No commit, remote, hosted CI result, source release, deployment, public checkpoint, or production environment is part of the documented state until the release workflow actually completes.

## Portfolio boundary

ArcadeRL Studio can demonstrate engineering judgment around reproducibility, fail-closed provenance, local job reliability, usable RL operations, descriptive comparison, and honest evidence. It cannot honestly be presented as a general game-playing system, a state-of-the-art agent, a multi-algorithm framework, a multi-user production platform, or evidence of broad performance across training seeds and environments.
