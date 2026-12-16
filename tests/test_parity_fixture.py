"""The C++ tracker test data must still match what the Python tracker does (v0.3a)."""

from pathlib import Path

import numpy as np

from sentinel_x.parity import (
    read_detections,
    read_tracks,
    run_tracker,
    synthetic_frames,
    write_detections,
    write_tracks,
)

DATA = Path(__file__).resolve().parent.parent / "cpp" / "tests" / "fixtures"


def test_fixture_detections_are_the_synthetic_scenario():
    stored = read_detections(DATA / "synthetic_detections.txt")
    fresh = synthetic_frames()
    assert len(stored) == len(fresh)
    for (t1, d1), (t2, d2) in zip(stored, fresh, strict=True):
        assert t1 == t2
        assert np.array_equal(d1, d2)


def test_python_tracker_still_gives_the_stored_tracks():
    rows = run_tracker(read_detections(DATA / "synthetic_detections.txt"))
    stored = read_tracks(DATA / "synthetic_tracks_python.txt")
    assert len(rows) == len(stored)
    for a, b in zip(rows, stored, strict=True):
        assert a[1] == b[1]
        assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_files_round_trip_exactly(tmp_path):
    frames = [(0.1, np.array([[1.0 / 3, -2.5e-7]])), (0.2, np.zeros((0, 2)))]
    write_detections(tmp_path / "d.txt", frames)
    back = read_detections(tmp_path / "d.txt")
    assert back[0][1][0, 0] == 1.0 / 3 and back[1][1].shape == (0, 2)
    write_tracks(tmp_path / "t.txt", [(0.1, 7, 1.0 / 3, 2.0, -0.5, 1e-9)])
    assert read_tracks(tmp_path / "t.txt") == [(0.1, 7, 1.0 / 3, 2.0, -0.5, 1e-9)]
