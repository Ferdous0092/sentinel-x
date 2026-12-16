"""Plain-text files shared by the Python and the C++ tracker (v0.3a parity test).

Detections, one line per lidar frame::

    t n x1 y1 x2 y2 ... xn yn

Reported tracks, one line per confirmed track per frame::

    t track_id x y vx vy

Numbers are written with 17 significant digits, enough to read back exactly
the same float64 in both languages. ``run_tracker`` runs the PYTHON tracker
on such frames; ``cpp/apps/track_detections.cpp`` does the same in C++, and
``examples/compare_parity.py`` checks that both give the same tracks.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sentinel_x.mot import MotConfig, MultiTargetTracker

Frame = tuple[float, np.ndarray]  # (t, (K, 2) detections)
TrackRow = tuple[float, int, float, float, float, float]  # t, id, x, y, vx, vy


def _num(v: float) -> str:
    return f"{v:.17g}"


def write_detections(path: str | Path, frames: list[Frame]) -> None:
    lines = []
    for t, dets in frames:
        d = np.asarray(dets, dtype=float).reshape(-1, 2)
        lines.append(" ".join([_num(t), str(len(d))] + [_num(v) for v in d.ravel()]))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_detections(path: str | Path) -> list[Frame]:
    frames = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        t, n = float(parts[0]), int(parts[1])
        xy = np.array([float(v) for v in parts[2 : 2 + 2 * n]]).reshape(-1, 2)
        frames.append((t, xy))
    return frames


def track_line(row: TrackRow) -> str:
    """One reported track as a line of the tracks file (with newline)."""
    t, i, x, y, vx, vy = row
    return f"{_num(t)} {i} {_num(x)} {_num(y)} {_num(vx)} {_num(vy)}\n"


def write_tracks(path: str | Path, rows: list[TrackRow]) -> None:
    Path(path).write_text("".join(track_line(row) for row in rows), encoding="utf-8")


def read_tracks(path: str | Path) -> list[TrackRow]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t, i, x, y, vx, vy = line.split()
            rows.append((float(t), int(i), float(x), float(y), float(vx), float(vy)))
    return rows


def run_tracker(frames: list[Frame], config: MotConfig | None = None) -> list[TrackRow]:
    """The Python multi-target tracker on ``frames``; the reported tracks as rows."""
    tracker = MultiTargetTracker(config or MotConfig())
    rows = []
    for t, dets in frames:
        for trk in tracker.step(t, dets):
            rows.append((t, trk.track_id, *(float(v) for v in trk.x)))
    return rows


def synthetic_frames() -> list[Frame]:
    """Small deterministic scenario for the C++ unit test (no random generator).

    Car A drives +x at 8 m/s, car B drives -y at 5 m/s and crosses A's path,
    car C stands still; B is hidden for 0.5 s; a false detection appears
    every 7th frame. 60 frames at 10 Hz.
    """
    frames = []
    for k in range(60):
        t = 0.1 * k
        dets = []
        for i, (x0, y0, vx, vy) in enumerate([(-30, 5, 8, 0), (2, 30, 0, -5), (10, -8, 0, 0)]):
            if i == 1 and 20 <= k < 25:
                continue
            nx = 0.2 * math.sin(1.7 * k + 3 * i)
            ny = 0.15 * math.cos(2.3 * k + 5 * i)
            dets.append((x0 + vx * t + nx, y0 + vy * t + ny))
        if k % 7 == 3:
            dets.append((25 * math.cos(0.9 * k), 25 * math.sin(0.9 * k)))
        frames.append((t, np.array(dets)))
    return frames
