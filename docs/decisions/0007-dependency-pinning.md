# ADR-0007: pip with a constraints file per Python version

- Status: Accepted (T01 preflight, 2026-12-15)
- Date: 2026-12-14
- Task: T01

## Context

Results must be reproducible with known package versions. The core has one
runtime dependency (numpy) and two development tools (pytest, ruff). GPU
packages need platform-specific builds.

## Decision

- `pyproject.toml` keeps minimum versions (`numpy>=1.24`), so the package
  installs on every supported Python.
- The exact versions of the working venv are recorded in
  `environment/constraints-py312.txt`, written by `scripts/freeze_env.py`.
- Reproduce with `python -m pip install -e ".[dev]" -c environment/constraints-py312.txt`.
- Re-run `freeze_env.py` and commit the result whenever a dependency changes.
- GPU and camera packages are optional extras in `pyproject.toml`
  (`camera`, `camera-gpu`, `camera-fast`); their tested versions are listed
  in `environment/README.md`. A lock file (uv) is still an option for later.

## Consequences

No extra tool to learn now. A constraints file only limits versions and never
forces an install, so the Windows file (which includes `colorama`) also works
on Linux.
