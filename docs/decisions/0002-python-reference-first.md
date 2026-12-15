# ADR-0002: Python reference first, package `sentinel_x`

- Status: Accepted
- Date: 2026-12-14
- Task: T00

## Context

The blueprint's layout uses `src/sentinelx/`. The first commit created
`src/sentinel_x/` with a tested simulator, a `pyproject.toml` and CI on Linux
and Windows.

## Decision

- Keep the package name `sentinel_x` (import) / `sentinel-x` (distribution).
  The blueprint's folder map applies with that name.
- Write every estimator first as a readable Python/NumPy reference with tests.
- Port to C++ (Eigen, CMake, GoogleTest) only after the Python version passes
  its tests. The Python outputs become the C++ golden test vectors.
- Create a folder from the blueprint's map only when its first real file
  arrives. No empty placeholder directories.

## Consequences

Renaming costs nothing now and would break imports later. The C++ port is a
separate, measurable task with a built-in correctness oracle.
