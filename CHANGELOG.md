# Changelog

## v0.1.0 (2026-12-15)

First release: a tested Python core for timing-aware tracking, a synthetic
benchmark and a first replay of real CARLA traffic. Results and limitations are
in the [README](README.md).

- T00 Repository foundation: decision log, requirements, hygiene check, CI on
  Linux and Windows.
- T01 Machine preflight and pinned Python environment.
- T02 Measurement event schema: integer-nanosecond times, truth kept out of the
  events, JSONL round trip.
- T03 Synthetic simulator: constant-velocity targets, lidar/camera/radar
  models, latency, timestamp jitter, clock-offset and noise faults.
- T04 Constant-velocity EKF (position and range-bearing updates) and tracker B1.
- T05 Fixed-lag reorder buffer B3 and current-time scoring.
- T06 C1 timestamp-uncertainty covariance and the constant-inflation baseline.
- T07 Innovation-adaptive noise B2 and the fault pilot with a run manifest.
- T08 CARLA 0.9.16 recorder and replay of recorded traffic through the trackers.
- T09 README with results and limitations, figures, this changelog.
