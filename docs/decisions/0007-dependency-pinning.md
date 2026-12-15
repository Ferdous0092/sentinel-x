# ADR-0007: pip with a constraints file per Python version

- Status: Accepted (T01 preflight, 2026-12-15)
- Date: 2026-12-14
- Task: T01

## Context

The blueprint asks for locked dependencies. The core has one runtime
dependency (numpy) and two development tools (pytest, ruff). PyTorch and
TensorRT arrive later and need platform-specific package indexes.

## Decision (proposed)

- `pyproject.toml` keeps minimum versions (`numpy>=1.24`), so the package
  installs on every supported Python.
- The exact versions of the working venv are recorded in
  `environment/constraints-py312.txt`, written by `scripts/freeze_env.py`.
- Reproduce with `python -m pip install -e ".[dev]" -c environment/constraints-py312.txt`.
- Re-run `freeze_env.py` and commit the result whenever a dependency changes.
- Revisit (uv lock file or a conda environment) when the GPU stack arrives.

## Consequences

No extra tool to learn now. A constraints file only limits versions and never
forces an install, so the Windows file (which includes `colorama`) also works
on Linux.
