# Decision log

Every decision that changes scope, interfaces, the research claims or the
toolchain gets a short Architecture Decision Record (ADR) here, so that
"why did you do it this way?" has a written, dated answer.

How to add one:

1. Copy `0000-template.md` to the next free number, e.g. `0008-short-title.md`.
2. Fill in Context, Decision and Consequences. Keep it under one page.
3. Status is `Proposed` until decided, then `Accepted`. Never delete an
   ADR: if a later one replaces it, set `Superseded by ADR-00NN`.
4. Add a row to the table below in the same commit.

| ADR | Title | Status | Task |
|-----|-------|--------|------|
| [0001](0001-scope-tiers-and-software-only-core.md) | Scope tiers and a software-only core | Accepted | T00 |
| [0002](0002-python-reference-first.md) | Python reference first, package `sentinel_x` | Accepted | T00 |
| [0003](0003-truth-isolation.md) | Ground truth is isolated from the tracker | Accepted, implemented in T02 | T00 |
| [0004](0004-time-representation.md) | Integer nanoseconds at the schema boundary | Accepted | T02 |
| [0005](0005-contribution-registry.md) | One registry for the timing methods | Accepted | T00 |
| [0006](0006-python-and-os-environment.md) | Python 3.12 on Windows, CARLA pinned to 0.9.16 | Accepted, point 4 superseded by 0010 | T01 |
| [0007](0007-dependency-pinning.md) | pip with a constraints file per Python version | Accepted | T01 |
| [0008](0008-camera-detector-yolox-onnx.md) | Camera detector: pretrained YOLOX-S through ONNX Runtime | Accepted | T14b |
| [0009](0009-multi-target-tracker-and-evaluation.md) | Multi-target tracker design and dev/test protocol | Accepted | T13 |
| [0010](0010-ros2-lyrical-in-docker.md) | ROS 2 Lyrical in Docker on Ubuntu 26.04 | Accepted | v0.3c |
| [0011](0011-cpp-port-with-parity.md) | C++ port of the tracker, checked by parity with Python | Accepted | v0.3a |
