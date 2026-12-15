#!/usr/bin/env python3
"""Write the exact package versions of the active venv to a constraints file (task T01).

    python scripts/freeze_env.py            # writes environment/constraints-py312.txt

Use the file later to reproduce the same environment on any OS:

    python -m pip install -e ".[dev]" -c environment/constraints-py312.txt

Why a script instead of ``pip freeze > file``: Windows PowerShell 5.1 writes
``>`` output as UTF-16, which Git shows as a binary file. This always writes
UTF-8 with LF line endings and leaves out the editable project itself.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    if sys.prefix == sys.base_prefix:
        print("ERROR: activate the project venv first (see environment/README.md).")
        return 1
    tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    pins = sorted((line.strip() for line in frozen.splitlines() if line.strip()), key=str.lower)
    out = REPO_ROOT / "environment" / f"constraints-{tag}.txt"
    header = (
        f"# Exact versions of a working SENTINEL-X {tag} venv, written by scripts/freeze_env.py.\n"
        f'# Install with: python -m pip install -e ".[dev]" -c environment/{out.name}\n'
    )
    out.write_text(header + "\n".join(pins) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(pins)} pins to environment/{out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
