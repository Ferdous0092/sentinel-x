# Environment manifest

What this project runs on, which versions are pinned, and the evidence that
each one works. "Planned" becomes "Verified" only with a preflight record or
a passing run, committed next to this file.

## Machine profile (from `scripts/preflight.py`, task T01)

| Item | Value | Source |
|------|-------|--------|
| OS | Windows 11, build 26300 | `preflight/*.json` |
| CPU | Intel Core Ultra 7 255HX, 20 logical cores | |
| RAM total | 31.4 GiB | |
| Disk free on the repo drive | 563.3 GiB of 951.5 GiB | |
| GPU, VRAM | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB (compute capability 12.0) | |
| NVIDIA driver, CUDA (driver API) | 617.71, CUDA 13.4 | |

## Toolchain

| Component | Version / pin | Needed from | Status |
|-----------|---------------|-------------|--------|
| Python | 3.12.x, 64-bit, venv in `.venv/` | T01 | Verified (T01): 3.12.10 |
| numpy, pytest, ruff | exact pins in `constraints-py312.txt` | T01 | Verified (T01): numpy 2.5.5, pytest 9.2.0, ruff 0.17.7 |
| Git | any recent 2.x | T00 | Verified (T01): 2.55.0 |
| NVIDIA driver | R570 or newer (Blackwell) | T01 check, used from T08 | Verified (T01): 617.71 |
| CUDA (driver API) | 12.8 or newer | T01 check, used from T08 | Verified (T01): 13.4 |
| CARLA server + client | 0.9.16 + `carla==0.9.16` (not 1.0, see ADR-0006) | T08 | Planned |
| PyTorch | build for CUDA 12.8 or newer | camera task | Planned |
| TensorRT | 10.8 or newer | optimisation task | Planned |
| ROS 2 | Jazzy (Ubuntu 24.04, Python 3.12) | ROS 2 task | Planned |
| C++ toolchain | CMake, Eigen, GoogleTest, MSVC or GCC | C++ port | Planned |

## Open items

- Windows long paths are disabled (preflight WARN). Not needed yet; enable
  before CARLA or ROS 2 work if a path error appears.

## Records

- `preflight/` holds one JSON file per preflight run. The files contain no
  host name, user name or home-directory path.
- `constraints-py312.txt` is the exact package set of the working venv,
  written by `scripts/freeze_env.py`.
