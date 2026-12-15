# ADR-0003: Ground truth is isolated from the tracker

- Status: Accepted (implemented in T02: `sentinel_x.events`)
- Date: 2026-12-14
- Task: T00

## Context

Blueprint p. 6 and p. 9: ground-truth IDs, true capture times and injected
fault parameters stay private to the evaluator. In the first commit, the
simulator's `Measurement` carries `true_time`, `true_clock_offset`,
`true_noise_scale` and `target_id` in the same object as `z`. Isolation
therefore works only by convention: one accidental `m.true_time` in a filter
would improve every result without any test failing.

## Decision

- T02 splits the record into an operational `MeasurementEvent` (what a real
  fusion node receives) and an evaluator-only `TruthRecord`, joined by
  `(sensor_id, sequence_id)`.
- The tracker API accepts `MeasurementEvent` only. A unit test checks that it
  rejects anything else.
- `timestamp_std_ns` in an event is the sensor's *declared* specification
  from configuration, never the value the fault injector used.
- Known data association (`target_id`) is allowed only in an explicitly
  labelled oracle mode, reported separately.

## Consequences

Slightly more plumbing in the simulator and evaluator. In exchange, results
cannot be inflated by accidental truth leakage, and the C1 experiment can
test a mismatch between declared and actual timestamp jitter.
