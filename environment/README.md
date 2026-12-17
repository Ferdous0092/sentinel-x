# Environment manifest

What this project runs on, which versions are pinned, and the evidence that
each one works. A component is marked "Verified" only with a preflight
record or a passing run in the task named.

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

| Component | Version | Used for | Status |
|-----------|---------|----------|--------|
| Python | 3.12.10, 64-bit, venv in `.venv/` | core, examples | Verified (T01) |
| numpy, pytest, ruff | exact pins in `constraints-py312.txt` | core, tests, lint | Verified (T01) |
| Git | 2.55.0 | | Verified (T01) |
| NVIDIA driver, CUDA (driver API) | 617.71, CUDA 13.4 | GPU work | Verified (T01) |
| CARLA server + client | 0.9.16 + `carla==0.9.16`, own venv | recordings (T08, T11) | Verified (T08) |
| onnxruntime-gpu | 1.32.0 (CUDA 13) | YOLOX on the GPU | Verified (v0.3b) |
| TensorRT | `tensorrt-cu13==10.16.1.11` (11.x does not load with onnxruntime 1.32) | YOLOX fp16 engine | Verified (v0.3b) |
| OpenCV | `opencv-python-headless` 5.1.0 | image reading and resizing | Verified (v0.3b) |
| WSL 2 | Ubuntu 26.04 | C++ build, Docker | Verified (v0.3a) |
| C++ toolchain | g++ 15.2, CMake 4.2.3, Ninja, Eigen 3.4, GoogleTest 1.17 | C++ tracker | Verified (v0.3a) |
| Docker Engine | `docker.io` in WSL 2 | ROS 2 image | Verified (v0.3c) |
| ROS 2 | Lyrical Luth, image `ros:lyrical-ros-base` (Ubuntu 26.04, Python 3.14) | ROS 2 nodes | Verified (v0.3c) |

## Open items

- Windows long paths are disabled (preflight WARN). No path error so far.
- `constraints-py312.txt` pins the core, test and plot packages (numpy,
  pytest, ruff, matplotlib); the optional GPU and camera packages are
  listed in the table above.

## Records

- `preflight/` holds one JSON file per preflight run. The files contain no
  host name, user name or home-directory path.
- `constraints-py312.txt` is the exact package set of the working venv,
  written by `scripts/freeze_env.py`.
