"""The README must not point at files that do not exist (T09)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"

# Markdown links and images: [text](target) or ![alt](target)
LINK = re.compile(r"\]\(([^)\s]+)\)")


def local_targets(text):
    for target in LINK.findall(text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        yield target.split("#", 1)[0]


def test_readme_links_point_to_existing_files():
    text = README.read_text(encoding="utf-8")
    missing = [t for t in local_targets(text) if not (ROOT / t).exists()]
    assert missing == []


def test_readme_shows_the_figures():
    text = README.read_text(encoding="utf-8")
    for name in ("lag_tradeoff.png", "jitter.png", "carla_tracking.png"):
        assert f"docs/figures/{name}" in text


def test_figures_are_small():
    # PNGs in docs/ are committed (see .gitignore); keep the repository light.
    for png in (ROOT / "docs" / "figures").glob("*.png"):
        assert png.stat().st_size < 1_000_000, png.name
