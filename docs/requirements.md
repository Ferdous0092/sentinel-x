# Requirements and traceability

Source: SENTINEL-X Hybrid Blueprint v1.0 (December 2026, kept outside this
repository), pages 3, 21 and 22. Status is updated in the same commit as the
evidence.

## Requirements

| ID | Requirement | Evidence that proves it | Task | Status |
|----|-------------|-------------------------|------|--------|
| REQ-01 | Software-only; no physical sensor or board needed | Fresh clone + `pip install -e ".[dev]"` + `pytest` passes on Windows and Linux CI | T00, T01 | In progress |
| REQ-02 | Correct coordinate and time conventions | Transform, sign and timestamp unit tests | T02, T08 | In progress (timestamps: T02) |
| REQ-03 | Delayed observations handled with bounded history | Chronological-equivalence test and a measured lag budget | T05 | Done (T05: `tests/test_fixed_lag.py`, `examples/compare_lag.py`) |
| REQ-04 | Calibrated uncertainty without oracle inputs | Held-out coverage and availability plots | T06, later C3 | Open |
| REQ-05 | Warning reliability compared at matched operating points | Paired event-level miss vs false-warning curves | later C3 | Open |
| REQ-06 | Actual computation delay and workload measured | Timing trace logs and replay comparison | later C4 | Open |
| REQ-07 | Licenses, dependencies and provenance documented | `LICENSE`, `THIRD_PARTY_NOTICES.md`, `environment/`, run manifests | T00, T01 | In progress |

## Delivery tiers

| Tier | Definition of done |
|------|--------------------|
| A, core proof | Reproducible CPU replay, tests on known trajectories, paired clean vs compound-fault results |
| B, hiring demo | Recorded CARLA scene with camera, LiDAR and radar, fused tracks, timing, uncertainty, warning, README and short video |
| C, flagship extension | Synthetic radar DSP, pretrained 3D detector, measured contention, optimised inference, real-data check, ROS 2 dashboard |
| D, stretch | VB / Student-t / IMM, more sensors, ego EKF, extra ADAS functions |

## First sprint

| Task | Action | Done when |
|------|--------|-----------|
| T00 | Repository foundation: decision log, requirements, environment manifest, hygiene check | CI green, hygiene check passes, no raw data |
| T01 | Preflight of the development machine; choose the Python environment | Preflight JSON committed, ADR-0006 accepted, tests pass locally |
| T02 | Measurement schema, event clock, validation | Bad dimensions and timestamps rejected; deterministic round trip |
| T03 | Synthetic single-target trajectories (largely done in the first commit) | Fixed seeds, isolated truth |
| T04 | Constant-velocity KF/EKF reference and baseline B1 | Prediction/update verified against reference values |
| T05 | Event replay with known delays, fixed-lag buffer B3 | Chronological equivalence in the linear case |
| T06 | Timestamp jitter and C1 covariance inflation | Zero-jitter equivalence; RMSE and NEES under jitter vs B3 and B3+κ |
| T07 | Quality corruption, adaptive baseline B2, pilot matrix | Paired results with a run manifest |
| T08 | Minimal CARLA recording converted to events | One reproducible recording replayed through the core |
| T09 | README, plots, limitations, short clip; tag v0.1 | Actual results only |
