# ADR-0005: One registry for the timing methods

- Status: Accepted (2026-12-17)
- Date: 2026-12-14
- Task: T00

## Context

The first plan listed five candidate contributions C1 to C5 with
hypotheses H1 to H5, where C5 meant a compound-fault benchmark. During
T10 the name C5 was used for the clock-fault isolation method instead, and
the README, results and code use it that way. Two meanings for one name
confuse readers.

## Decision

The names in the code and the README are the registry:

| Name | Meaning | Where |
|------|---------|-------|
| B1 | EKF, arrival order, late measurements dropped | `ekf.B1Tracker` |
| B3 | B1 behind a fixed-lag reorder buffer | `fixed_lag.FixedLagTracker` |
| B2 | Innovation-adaptive measurement noise | `B1Tracker(adaptive_r=True)` |
| C1 | Timestamp uncertainty added to the measurement covariance | `ekf.timestamp_covariance` |
| C5 | Clock-fault isolation; hypothesis H5: a clock fault can be told apart online from noise degradation, because its residual grows with target velocity | `fault_isolation` |

C2 (likelihood-fitted noise prior), C3 (integrity and warning evaluation)
and C4 (measured computational timing as a contribution) are not part of
v1.0. They stay in `roadmap.md` under Later.

## Consequences

README, results and code use these names only. No novelty is claimed for
any of them: each builds on cited published work.
