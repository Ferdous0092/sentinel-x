# v0.3a: the C++ core, step 1 (build system, EKF, tests)

## Why C++ at all

The Python version is the reference: easy to read, easy to plot, slow.
Cars run perception in C++ (or CUDA) because it is fast, has predictable
timing (no garbage collector pauses) and runs on embedded boards like the
Jetson. Almost every ADAS/AV job asks for it. v0.3 ports the TRACKER (not
the plots or scripts) and proves the port is right by comparing it with
Python on the same inputs.

## The tools, mapped to what you know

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

## Your task: write predict()

`cpp/src/ekf.cpp` has `predict()` as a TODO. It is the same two lines as
the Python version:

    x_pred = F x
    P_pred = F P F^T + Q

Use `transition(dt)` and `process_noise(dt, q)` and return a `Belief`.
Build and test (in Ubuntu, from the repository root):

    cmake -S cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build/cpp
    ctest --test-dir build/cpp --output-on-failure

Until you write it, `Predict.MatchesPython` fails (4 of 5 pass). When all 5
pass, your C++ gives the same numbers as Python to 12 decimal places.

## Interview questions

- Why `const Belief&` and not `Belief`? (No copy; and the caller's belief
  cannot be changed by accident.)
- Why fixed-size `Matrix4d` for the state but `MatrixXd` for H and R?
- Why the Joseph form for P in `update` instead of `(I - K H) P`? (It stays
  symmetric and positive definite even with rounding errors.)
- How do you know the port is correct? (Same inputs, same outputs as the
  tested Python reference, checked in CI.)
