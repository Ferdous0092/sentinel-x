# v0.3a: the C++ core, step 1 (build system, EKF, tests)

## Why C++ at all

The Python version is the reference: easy to read, easy to plot, slow.
Cars run perception in C++ (or CUDA) because it is fast, has predictable
timing (no garbage collector pauses) and runs on embedded boards like the
Jetson; much production ADAS/AV software is written in it. v0.3 ports the
tracker (not the plots or scripts) and proves the port is right by comparing
it with Python on the same inputs.

## The tools and their Python counterparts

| C++ | Python equivalent | Job |
|---|---|---|
| g++ | the `python` interpreter | turns source code into a program |
| CMake (`CMakeLists.txt`) | `pyproject.toml` + pip | says which files form the library and the tests, finds dependencies |
| Ninja | (no equivalent) | runs the compiler fast; CMake writes its instructions |
| Eigen | NumPy | vectors and matrices |
| GoogleTest | pytest | `TEST(...)` blocks, `EXPECT_NEAR` instead of `assert abs(a - b) < tol` |
| ctest | `pytest` command | runs all tests |
| clang-format | ruff format | one fixed code style |

## Files

```
cpp/
  CMakeLists.txt            library "sentinel" + test program "sentinel_tests"
  include/sentinel/ekf.hpp  the HEADER: what exists (types, function signatures)
  src/ekf.cpp               the SOURCE: how it works (function bodies)
  tests/test_ekf.cpp        GoogleTest tests with numbers taken from Python
  .clang-format             Google style, 100 columns (CI checks it)
```

Header vs source: other files `#include` the header to learn what they can
call; only the source holds the code. Python has no such split.

## Key C++ ideas in ekf.hpp / ekf.cpp

- `Eigen::Vector4d`, `Eigen::Matrix4d`: fixed-size 4-vector and 4x4 matrix
  (size known at compile time, very fast). `Eigen::VectorXd` / `MatrixXd`
  are dynamic size, used in `update` because a measurement can have 2 or 3
  numbers.
- `const Belief& b`: pass by reference ("look at it, do not copy it"), and
  `const` = the function promises not to change it. Python always passes
  references; C++ copies unless you say `&`.
- `F * P * F.transpose()`: Eigen overloads `*` as matrix product (NumPy
  uses `@`). Careful: in Eigen `*` between matrices is the matrix product,
  `cwiseProduct` is element-wise.
- `throw std::invalid_argument(...)`: the C++ `raise ValueError(...)`.
- `namespace sentinel { ... }`: like a Python module name, avoids clashes.

## predict()

`predict()` in `cpp/src/ekf.cpp` is the same two lines as the Python
version:

    x_pred = F x
    P_pred = F P F^T + Q

It uses `transition(dt)` and `process_noise(dt, q)` and returns a
`Belief`. Build and test (Linux or WSL, from the repository root):

    cmake -S cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build/cpp
    ctest --test-dir build/cpp --output-on-failure

`Predict.MatchesPython` and the other EKF tests compare with numbers from
the Python version to 12 decimal places.

## Design notes

- Functions take `const Belief&`: no copy, and the caller's belief cannot
  be changed by accident.
- The state uses fixed-size `Matrix4d`; H and R use `MatrixXd` because a
  measurement can have 2 or 3 components.
- `update` uses the Joseph form for P instead of `(I - K H) P`: it stays
  symmetric and positive definite even with rounding errors.
- Correctness of the port is checked by comparison with the tested Python
  reference on the same inputs, in CI.

# Step 2: Hungarian algorithm, multi-target tracker, parity test

## New files

```
cpp/include/sentinel/hungarian.hpp, src/hungarian.cpp   assignment (association.py)
cpp/include/sentinel/mot.hpp,       src/mot.cpp         tracker (mot.py, lidar only)
cpp/apps/track_detections.cpp      command-line tool: detections file -> tracks file
cpp/tests/test_hungarian.cpp       vs brute force on 300 random matrices
cpp/tests/test_mot.cpp             confirm/delete rules + SAME tracks as Python
cpp/tests/fixtures/                    small scenario written by the Python tracker
src/sentinel_x/parity.py           the shared text format + synthetic scenario
examples/export_detections.py      real CARLA runs -> detections + Python tracks
examples/compare_parity.py         Python tracks vs C++ tracks + MOTA of both
```

## What "parity" means and why it is a strong test

Both trackers get exactly the same detections (the file), and must report
the same tracks: same IDs in every frame, states equal to about 1e-12 m.
If that holds, every metric (MOTA, IDF1, ...) is equal automatically. The
Python version was tested and scored in T13; the C++ version inherits that
trust only through this check.

Two levels:

1. **In CI, every PR:** `Mot.SameTracksAsPythonOnSyntheticScenario` (C++)
   reads a 60-frame scenario with crossing cars, an occlusion and false
   detections, and compares with the tracks the Python tracker wrote. A
   pytest (`tests/test_parity_fixture.py`) checks the Python side still
   gives those tracks, so a change in either language breaks a test.
2. **On recorded CARLA runs:** `export_detections.py` -> `track_detections`
   -> `compare_parity.py`.

## Things that had to match exactly

- The Hungarian algorithm returns the first best column on ties, in the same
  order as the NumPy version. A different but equally good assignment would
  give other track IDs, and parity would fail although both are "correct".
- Order of operations: matched pairs of the strict round first, then the
  second (metres) round; new tracks in detection order; reported tracks in
  list order.
- Floating point: tiny differences (1e-15) are normal because C++ and NumPy
  add numbers in a slightly different order; that is why the tolerance is
  1e-9, not 0.

## C++ ideas used here

- `std::vector`, `std::set`, `std::pair`: list, set, tuple.
- `std::optional<double> second_gate_m = 3.0;` is Python's `float | None`;
  `if (c.second_gate_m)` checks for None, `*c.second_gate_m` reads the value.
- `for (const auto& [i, j] : pairs)`: structured binding, like
  `for i, j in pairs`.
- `class ... { public: ... private: ... }`: the tracker's tracks can only be
  changed through `step`; others may only read them (`tracks()` is `const`).

## Timing

`track_detections` prints how long the C++ tracker took (I/O excluded),
`export_detections.py` the same for Python. On the dev runs the C++
tracker was about 130x faster (`docs/results/v03a-cpp-parity.md`). It is a
fair comparison of the same algorithm on the same input, but on one laptop
and without any optimisation work, so it is a single measurement, not a
benchmark.
