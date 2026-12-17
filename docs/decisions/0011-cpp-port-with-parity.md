# ADR-0011: C++ port of the tracker, checked by parity with Python

- Status: Accepted
- Date: 2026-12-16
- Task: v0.3a

## Context

ADR-0002 keeps Python as the reference. Embedded targets and ROS 2 nodes
need a faster tracker with predictable timing. A port must not change any
result.

## Decision

- Port the EKF, the Hungarian algorithm and the lidar multi-target tracker
  to C++17 (Eigen, GoogleTest, CMake). The radar update and fusion stay in
  Python for now.
- Same tie-breaking and order of operations as Python, so track IDs match.
- A fixture written by the Python tracker is compared in a C++ test on
  every pull request; full CARLA runs are compared with
  `examples/compare_parity.py`.

## Consequences

The C++ tracker inherits the Python tracker's evaluation: on the dev runs
it gives the same track IDs in every row, with position differences of
about 1e-14 m. Any intended change must be made in both languages.
