# Third-party notices

SENTINEL-X contains **no vendored third-party source code** (as of 0.1.0.dev0).
Everything under `src/`, `tests/`, `scripts/` and `examples/` was written for
this project.

## Dependencies (installed by pip, not redistributed)

| Package | License      | Used for                  |
|---------|--------------|---------------------------|
| numpy   | BSD-3-Clause | core numerics             |
| pytest  | MIT          | tests (dev only)          |
| ruff    | MIT          | lint and format (dev only)|

## Rules for adding third-party or earlier-project code

1. Check that the license allows reuse under this repository's MIT license.
2. Copy the original license text and copyright line into this file.
3. Record the source URL and commit, and what was changed.
4. Earlier projects (SLAM car, Edge-AI CARLA/Jetson, FMCW-MIMO radar) are
   reused only with confirmed rights. If they were group work, state exactly
   which parts are your own.
5. Results reported by other repositories are never presented as SENTINEL-X
   measurements.
