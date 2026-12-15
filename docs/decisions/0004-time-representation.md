# ADR-0004: Integer nanoseconds at the schema boundary

- Status: Accepted (T02, 2026-12-15)
- Date: 2026-12-14
- Task: T00

## Context

The blueprint's measurement contract uses integer nanoseconds
(`capture_time_ns`, `arrival_time_ns`). The current simulator uses float
seconds. ROS 2 time is `sec` + `nanosec` integers; CARLA reports float
seconds. Float64 precision is not the problem (about 2 ps at 10,000 s);
exact ordering, equality and identical behaviour in Python and C++ are.

## Decision

- Events crossing a module boundary carry `int64` nanoseconds.
- Inside one estimator, convert once to float seconds for arithmetic.
- Adapters (simulator, CARLA, ROS 2) convert exactly once, at the edge.

## Consequences

Replay ordering and tie-breaking become exact and language-independent. The
simulator needs a small conversion layer in T02.

## Implementation (T02)

`src/sentinel_x/events.py`: `MeasurementEvent` (tracker-facing, integer ns,
declared `timestamp_std_ns`), `TruthRecord` (evaluator-only, ADR-0003),
`from_simulation()` as the single conversion point, and a deterministic JSON
Lines format. Floats are rejected where nanoseconds are expected.
