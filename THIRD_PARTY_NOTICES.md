# Third-party notices

SENTINEL-X contains **no vendored third-party source code**. Everything
under `src/`, `tests/`, `scripts/`, `examples/`, `cpp/` and `ros2/` was
written for this project. Dependencies are installed by their own package
managers and are not redistributed here.

## Python packages (pip)

| Package | License | Used for |
|---------|---------|----------|
| numpy | BSD-3-Clause | core numerics |
| pytest | MIT | tests (dev only) |
| ruff | MIT | lint and format (dev only) |
| matplotlib | Matplotlib license (PSF-based) | plots in `examples/` (extra `viz`) |
| onnxruntime, onnxruntime-gpu | MIT | YOLOX inference (extras `camera`, `camera-gpu`) |
| opencv-python-headless | MIT (wrapper), OpenCV itself Apache-2.0 | image reading and resizing (extra `camera-fast`) |
| imageio-ffmpeg | BSD-2-Clause; the bundled ffmpeg binary has its own (L)GPL license | demo video (extra `video`) |
| tensorrt-cu13 | NVIDIA proprietary license | optional fp16 engine, installed separately |

## C++ and ROS 2

| Component | License | Used for |
|-----------|---------|----------|
| Eigen | MPL-2.0 | matrices in `cpp/` |
| GoogleTest | BSD-3-Clause | C++ tests |
| ROS 2 (Lyrical Luth, `ros:lyrical-ros-base` image) | Apache-2.0 (most packages) | nodes in `ros2/` |

## Models, data and simulator

| Item | License | Notes |
|------|---------|-------|
| YOLOX-S weights (`yolox_s.onnx`, Megvii) | Apache-2.0 | downloaded into `models/`, never committed |
| CARLA 0.9.16 | MIT (code), CC-BY (assets) | simulator for the recordings; recordings stay in `data/`, never committed |

## Rules for adding third-party code

1. Check that the license allows reuse under this repository's MIT license.
2. Copy the original license text and copyright line into this file.
3. Record the source URL and commit, and what was changed.
4. Results reported by other projects are never presented as SENTINEL-X
   measurements.
