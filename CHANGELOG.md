# Changelog

All notable changes to ArcadeRL Studio are documented here.

## 0.2.0 - Unreleased

Local implementation, the consolidated engineering gate, and the independent
no-blocker release review are complete; the first hosted CI run is pending.

### Added

- A fixed `checkpoint_evaluate` profile for one registered checkpoint: CPU,
  epsilon `0`, seeds `1000..1009`, raw episode records, reconciled population
  aggregates, and one immutable hashed evaluation artifact.
- Registry-backed checkpoint comparison in the API and dashboard. Deltas are
  calculated only for matching protocols; the result makes no winner,
  significance, or training-stability claim.
- `ArcadeRL/PixelCatch-v0`, a seeded, dependency-free synthetic pixel task,
  plus `pixel_catch_pipeline`. It proves a second environment through the same
  DQN/image train-to-playback lifecycle, not a second algorithm.

### Changed

- The API now exposes six closed, bounded profiles. `checkpoint_evaluate` is
  the only profile that accepts a `checkpoint_id`; arbitrary commands and
  runtime overrides remain rejected.
- Container inputs pin the Python `3.13.15` slim image by digest and pin
  `uv 0.11.18`. CI pins actions and its Linux Python/uv runtime.
- Tests use `httpx2` for Starlette's test client and fail on that compatibility
  deprecation; SQLite connections are explicitly closed to prevent leaked
  resource warnings.
- Local macOS development uses Python `3.13.12`; container and CI verification
  target Linux Python `3.13.15`. No cross-platform bit identity is claimed.

### Evidence boundary

- The included learning evidence remains descriptive and limited to one local
  Pong training seed. It does not establish convergence, robustness,
  human-level performance, or cross-hardware determinism.
- Historical summaries remain sanitized derived evidence; historical
  checkpoint bytes are intentionally absent.
- The product remains local-only, single-user, single-worker, and no-auth.
  Git/GitHub source release work is authorized after the final gate;
  production deployment and public model binaries are outside this release.
