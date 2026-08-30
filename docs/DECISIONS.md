# ArcadeRL Studio Decision Log

**Status:** append-only record of consequential product and architecture choices
**Reviewed:** 2026-08-30

Architecture describes the current system. This log records why important choices were made and when they should be reconsidered. Do not rewrite an accepted decision after implementation; add a superseding entry instead.

| ID | Date | Status | Decision | Rationale and consequences | Revisit when |
|---|---|---|---|---|---|
| ARS-001 | 2026-08-22 | Accepted | Use one installable Python product. | Keeps the engine, runtime, API, and dashboard inspectable and locally operable. | A proven boundary requires independent scaling or release cadence. |
| ARS-002 | 2026-08-22 | Accepted | Store queryable lifecycle state in SQLite and payload bytes on the filesystem. | Supplies transactions and local queries without a database service; artifact hashes retain byte identity. | Multiple concurrent writers or remote workers become a measured requirement. |
| ARS-003 | 2026-08-22 | Accepted | Run one allowlisted worker subprocess per experiment. | Provides isolation, cancellation, persisted output, and stale-process reconciliation without a queue service. | Parallel execution becomes a product requirement with an explicit resource model. |
| ARS-004 | 2026-08-22 | Accepted | Serve FastAPI and dependency-free dashboard assets in one process. | One command provides API and UI without Node or a second deployment unit. | UI complexity produces evidence that a separate frontend build is cheaper to maintain. |
| ARS-005 | 2026-08-22 | Accepted | Default to loopback-only, single-user, no-auth operation. | Matches the local product boundary and avoids implying production security. | Remote or shared access is explicitly approved with a threat model. |
| ARS-006 | 2026-08-22 | Accepted | Treat registry records and verified artifacts as lifecycle truth. | Files or report values alone cannot imply a successful run; completion fails closed on inconsistent evidence. | Never for weaker evidence; schema changes require migration and compatibility tests. |
| ARS-007 | 2026-08-22 | Accepted | Label checkpoint resume as a discontinuous warm restart. | Replay and emulator state are not serialized, so exact continuation cannot be claimed. | Both states are serialized, restored, and verified end to end. |
| ARS-008 | 2026-08-22 | Accepted | Keep public evidence derived, sanitized, and limitation-bound. | Preserves useful provenance without private material, model binaries, or unsupported performance claims. | New evidence has an explicit public license and passes the same boundary gates. |
| ARS-009 | 2026-08-30 | Accepted | Prioritize multi-seed evaluation depth before backend breadth. | The present single-training-seed evidence is the largest product credibility gap; another adapter would not resolve it. | Registered repeated evaluation and comparison acceptance gates pass. |
| ARS-010 | 2026-08-30 | Accepted | Keep GitHub creation, first commit, push, and publication approval-gated. | The verified product remains local and unborn; external publication changes its public boundary and release claims. | Navid explicitly authorizes the specific Git/GitHub actions. |
| ARS-011 | 2026-08-30 | Accepted | Fix checkpoint evaluation to CPU, epsilon `0`, and ordered seeds `1000..1009`; compare only registry-backed protocol matches. | A closed protocol makes repeated evaluations auditable. One immutable evaluation artifact and raw episodes prevent hand-entered report values. Device/runtime differences remain warnings; no winner, significance, or training-stability claim is produced. | Multiple supported protocols have a validated selection and compatibility model. |
| ARS-012 | 2026-08-30 | Accepted | Use dependency-free `ArcadeRL/PixelCatch-v0` as the second environment proof. | It reuses the raw `uint8` image contract and complete DQN lifecycle without adding assets, emulator dependencies, or another network family. This proves the environment seam only; algorithm extensibility remains unproven. | A second algorithm or materially different observation/action contract is justified and passes equivalent gates. |
| ARS-013 | 2026-08-30 | Accepted; supersedes the approval state in ARS-010 | Proceed with the final-gated Git/GitHub source release workflow. | Navid's explicit instruction satisfies the authorization trigger for the first commit, public GitHub repository, push, hosted CI, and source release after the local quality gate. No such external state is claimed until it occurs. Deployment, credential exposure, production mutation, purchases, and public model binaries remain unauthorized. | A requested action crosses the stated Git/GitHub source-release boundary. |
| ARS-014 | 2026-08-30 | Accepted | Require a green hosted workflow on the release commit before publishing the `v0.2.0` source tag/release. | The first public repository and hosted CI now exist; the release tag must resolve to a commit that independently passes the pinned workflow. | A future release changes source or verification inputs. |

## Decision quality gate

A new entry should name the context, chosen direction, meaningful downside, evidence used, and an observable revisit trigger. Routine implementation details do not need a decision record.
