# ADR-0006: Python 3.12 on Windows for the core, CARLA pinned to 0.9.16

- Status: Accepted (T01 preflight, 2026-12-15); point 4 (ROS 2 Jazzy)
  superseded by ADR-0010
- Date: 2026-12-14
- Task: T01

## Context

- CARLA 0.9.16 ships client wheels for Python 3.10, 3.11 and 3.12 only
  (PyPI, release notes of 16 Sep 2025).
- CARLA 1.0 (Unreal Engine 5.8) was released in November 2026, and
  `pip install carla` now installs 1.0. Client and server versions must
  match. Its UE5 predecessor 0.10.0 recommends 16 GB VRAM and warns that
  GPUs under 12 GB may not load Town 10. The laptop has 8 GB.
- ROS 2 Jazzy (LTS to May 2029) targets Ubuntu 24.04 with Python 3.12.
  ROS 2 Lyrical (LTS to May 2031) targets Ubuntu 26.04 and Windows 11.
- numpy 2.5 requires Python 3.12 or newer.
- Blackwell GPUs (RTX 50) need NVIDIA driver R570+ and CUDA 12.8+.
- CI already tests the core on Windows with Python 3.12.

## Decision

1. Python 3.12, 64-bit, one venv in `.venv/` at the repository root.
2. Windows-native development for the research core and the CARLA client.
3. CARLA server 0.9.16 (native Windows build) with `carla==0.9.16`. Look at
   CARLA 1.0 again only on a GPU with 12-16 GB or if 0.9.16 blocks progress.
4. ROS 2 Jazzy, by default in WSL2 Ubuntu 24.04. Decided in the ROS 2 task
   after a one-day spike; dual-boot Ubuntu only if WSL2 blocks.

## Consequences

Python 3.12 serves the core and the CARLA client (in its own venv); ROS 2
runs in Docker instead (ADR-0010). The UE4
CARLA line will be deprecated, which is accepted for this project's
lifetime. If the preflight shows a driver older than R570, update it (NVIDIA
App or nvidia.com) before any GPU task.
