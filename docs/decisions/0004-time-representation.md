# ADR-0004: Integer nanoseconds at the schema boundary

- Status: Proposed (decide in T02)
- Date: 2026-12-14
- Task: T00

## Context

The blueprint's measurement contract uses integer nanoseconds
(`capture_time_ns`, `arrival_time_ns`). The current simulator uses float
seconds. ROS 2 time is `sec` + `nanosec` integers; CARLA reports float
seconds. Float64 precision is not the problem (about 2 ps at 10,000 s);
exact ordering, equality and identical behaviour in Python and C++ are.

## Decision (proposed)

- Events crossing a module boundary carry `int64` nanoseconds.
- Inside one estimator, convert once to float seconds for arithmetic.
- Adapters (simulator, CARLA, ROS 2) convert exactly once, at the edge.

## Consequences

Replay ordering and tie-breaking become exact and language-independent. The
simulator needs a small conversion layer in T02.
