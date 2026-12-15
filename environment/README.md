# Environment manifest

What this project runs on, which versions are pinned, and the evidence that
each one works. "Planned" becomes "Verified" only with a preflight record or
a passing run, committed next to this file.

## Machine profile (from `scripts/preflight.py`, task T01)

| Item | Value | Source |
|------|-------|--------|
| OS | _fill from preflight_ | `preflight/*.json` |
| CPU | _fill from preflight_ | |
| RAM total | _fill from preflight_ | |
| Disk free on the repo drive | _fill from preflight_ | |
| GPU, VRAM | _fill from preflight_ | |
| NVIDIA driver, CUDA (driver API) | _fill from preflight_ | |

## Toolchain

| Component | Version / pin | Needed from | Status |
|-----------|---------------|-------------|--------|
| Python | 3.12.x, 64-bit, venv in `.venv/` | T01 | Planned (ADR-0006) |
| numpy, pytest, ruff | exact pins in `constraints-py312.txt` | T01 | Planned (ADR-0007) |
| Git | any recent 2.x | T00 | Planned |
| NVIDIA driver | R570 or newer (Blackwell) | T01 check, used from T08 | Planned |
| CUDA (driver API) | 12.8 or newer | T01 check, used from T08 | Planned |
| CARLA server + client | 0.9.16 + `carla==0.9.16` (not 1.0, see ADR-0006) | T08 | Planned |
| PyTorch | build for CUDA 12.8 or newer | camera task | Planned |
| TensorRT | 10.8 or newer | optimisation task | Planned |
| ROS 2 | Jazzy (Ubuntu 24.04, Python 3.12) | ROS 2 task | Planned |
| C++ toolchain | CMake, Eigen, GoogleTest, MSVC or GCC | C++ port | Planned |

## Records

- `preflight/` holds one JSON file per preflight run. The files contain no
  host name, user name or home-directory path.
- `constraints-py312.txt` is the exact package set of the working venv,
  written by `scripts/freeze_env.py`.
