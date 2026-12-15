# ADR-0001: Scope tiers and a software-only core

- Status: Accepted
- Date: 2026-12-14
- Task: T00

## Context

The hybrid blueprint v1.0 has 15 modules, five candidate contributions and
seven baselines. The original proposal promised a 100% software project, and
the laptop (RTX 5060 Laptop, 8 GB VRAM) cannot run every component at once.

## Decision

- The research core (tiers A) runs on CPU with Python and NumPy only, on
  synthetic or recorded data. No GPU, simulator, ROS 2 or MATLAB is needed to
  run its tests or reproduce its results.
- Tiers B (CARLA demo), C (radar DSP lab, learned detectors, C++/CUDA/TensorRT,
  ROS 2) and D (stretch) plug into the core through the measurement contract.
  They may never become a prerequisite for the core's tests.
- No physical sensors or boards. Hardware (Kria, Jetson, radar EVM) needs a
  new ADR and the supervisor's agreement.
- Raw recordings, datasets, model weights and videos never go into Git.
  `scripts/check_repo_hygiene.py` enforces this in CI.

## Consequences

The core stays reproducible on any laptop and in CI. Integration work is
real but always optional, so a broken CARLA or CUDA setup cannot block a
release.
