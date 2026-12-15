"""Tests for scripts/check_repo_hygiene.py (task T00)."""

from pathlib import Path

import check_repo_hygiene as hygiene


def _make_required(root: Path) -> None:
    for name in hygiene.REQUIRED_FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x\n", encoding="utf-8")


def test_this_repository_is_clean():
    """The real repository: required files present, no large or forbidden files."""
    files = hygiene.tracked_files()
    assert files, "git ls-files returned nothing; run the tests from a Git checkout"
    assert hygiene.find_problems(hygiene.REPO_ROOT, files) == []


def test_clean_tree_has_no_problems(tmp_path):
    _make_required(tmp_path)
    assert hygiene.find_problems(tmp_path, list(hygiene.REQUIRED_FILES)) == []


def test_missing_required_file_is_reported(tmp_path):
    _make_required(tmp_path)
    (tmp_path / "LICENSE").unlink()
    assert hygiene.find_problems(tmp_path, []) == ["missing required file: LICENSE"]


def test_large_file_is_reported(tmp_path):
    _make_required(tmp_path)
    (tmp_path / "big.csv").write_bytes(b"0" * 2048)
    problems = hygiene.find_problems(tmp_path, ["big.csv"], max_bytes=1024)
    assert len(problems) == 1
    assert problems[0].startswith("too large") and problems[0].endswith("big.csv")


def test_forbidden_suffix_is_reported_case_insensitively(tmp_path):
    _make_required(tmp_path)
    (tmp_path / "scene_001.MCAP").write_bytes(b"\x00")
    assert hygiene.find_problems(tmp_path, ["scene_001.MCAP"]) == [
        "forbidden file type '.MCAP': scene_001.MCAP"
    ]


def test_fixture_directory_may_hold_small_binary_data(tmp_path):
    _make_required(tmp_path)
    fixture = tmp_path / "tests" / "fixtures" / "two_points.pcd"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(b"\x00" * 16)
    assert hygiene.find_problems(tmp_path, ["tests/fixtures/two_points.pcd"]) == []
