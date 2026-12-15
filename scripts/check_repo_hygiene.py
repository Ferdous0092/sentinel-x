#!/usr/bin/env python3
"""Repository hygiene check (task T00).

Fails when the repository would contain something it must not: raw sensor
recordings, datasets, model weights, videos, or any tracked file above the
size limit. Also checks that the files every reviewer expects are present.

Standard library only, so it runs before any dependency is installed:

    git add -A
    python scripts/check_repo_hygiene.py

Exit code 0 = clean, 1 = problems found (listed on stdout).
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB; larger data belongs in a release asset or a dataset store

# Raw recordings, datasets, weights, archives and media (see ADR-0001).
FORBIDDEN_SUFFIXES = frozenset(
    {
        ".bag", ".db3", ".mcap",  # ROS bags
        ".pcd", ".ply", ".las", ".laz", ".bin",  # point clouds
        ".log",  # CARLA recorder files
        ".pt", ".pth", ".onnx", ".engine", ".plan", ".ckpt", ".h5",  # weights, engines
        ".zip", ".tar", ".gz", ".7z", ".rar",  # archives
        ".mp4", ".avi", ".mkv", ".mov",  # video
    }
)  # fmt: skip

# Small, deliberate test data may use otherwise forbidden formats here.
ALLOWED_PREFIXES = ("tests/fixtures/",)

REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    ".gitignore",
    ".gitattributes",
    "pyproject.toml",
    "docs/requirements.md",
    "docs/decisions/README.md",
    "environment/README.md",
)


def tracked_files(root: Path = REPO_ROOT) -> list[str]:
    """Paths (POSIX style, relative to ``root``) that Git tracks or has staged."""
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def find_problems(
    root: Path,
    files: Iterable[str],
    *,
    max_bytes: int = MAX_FILE_BYTES,
    required: Sequence[str] = REQUIRED_FILES,
) -> list[str]:
    """Return one human-readable line per problem; an empty list means clean."""
    problems = [f"missing required file: {n}" for n in required if not (root / n).is_file()]
    for rel in files:
        path = root / rel
        if not path.is_file():  # deleted in the working tree but still in the index
            continue
        size = path.stat().st_size
        if size > max_bytes:
            limit = max_bytes / 2**20
            problems.append(f"too large ({size / 2**20:.1f} MiB > {limit:.1f} MiB): {rel}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES and not rel.startswith(ALLOWED_PREFIXES):
            problems.append(f"forbidden file type {path.suffix!r}: {rel}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    del argv  # no options yet
    try:
        files = tracked_files()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: cannot list tracked files with git: {exc}")
        return 1
    problems = find_problems(REPO_ROOT, files)
    if problems:
        print(f"Repository hygiene: {len(problems)} problem(s)")
        for line in problems:
            print(f"  - {line}")
        return 1
    print(f"Repository hygiene: OK ({len(files)} tracked files checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
