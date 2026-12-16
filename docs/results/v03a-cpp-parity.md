# v0.3a results: C++ tracker = Python tracker

The C++ multi-target tracker (`cpp/src/mot.cpp`, Hungarian in
`cpp/src/hungarian.cpp`, EKF in `cpp/src/ekf.cpp`) was run on exactly the
same lidar detections as the Python tracker (T13c settings), exported by
`examples/export_detections.py`, and compared with
`examples/compare_parity.py`. Dev runs c4/run1, run4, run5 (seeds 1, 4, 5);
nothing is selected or tuned here, so no test seeds are needed.

## Same tracks

| Run | Track rows (Py / C++) | Same IDs in every row | Max position diff | Max velocity diff | MOTA (Py / C++) | IDF1 (Py / C++) | IDSW (Py / C++) |
|---|---|---|---|---|---|---|---|
| run1 | 3501 / 3501 | yes | 1.4e-14 m | 2.7e-14 m/s | 79.4 / 79.4 % | 72.4 / 72.4 % | 41 / 41 |
| run4 | 3556 / 3556 | yes | 7.1e-15 m | 2.2e-14 m/s | 68.3 / 68.3 % | 69.4 / 69.4 % | 43 / 43 |
| run5 | 3332 / 3332 | yes | 7.1e-15 m | 2.5e-14 m/s | 56.8 / 56.8 % | 58.1 / 58.1 % | 52 / 52 |

Differences of 1e-14 are floating-point rounding (C++ and NumPy add in a
slightly different order). The track IDs, and therefore every metric, are
identical. CI checks the same thing on every pull request with a small
synthetic scenario (`cpp/tests/fixtures/`).

## Speed (tracker only, file reading excluded)

| Run | Python (per frame) | C++ (per frame) | Ratio |
|---|---|---|---|
| run1 | 2007 us | 15.5 us | about 130x |
| run4 | 2272 us | 17.4 us | about 130x |
| run5 | 1642 us | 12.4 us | about 130x |

About 11 detections and 12 tracks per frame. Same laptop (Intel Core
Ultra 7 255HX); Python 3.12 + NumPy on Windows, C++ (g++ 15.2, `-O3` via
CMake Release) in WSL2 Ubuntu 26.04; one run each, no warm-up, no
optimisation work in either version.

What this means and does not mean:

- Both are far below the 100 ms between lidar frames, so Python was
  already fast enough for this roadside scene. The C++ version matters for
  embedded boards (Jetson), more objects, or running the whole pipeline
  inside a ROS 2 node.
- Most of Python's time is overhead per call on tiny 2x2 and 4x4 matrices,
  where NumPy is slow and fixed-size Eigen matrices are fast. The ratio
  would be smaller for large matrices.
- Single timing runs on a laptop vary by tens of percent; quote "about two
  orders of magnitude in this test", not an exact factor.
