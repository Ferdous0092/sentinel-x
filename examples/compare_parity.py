"""Do the C++ and the Python tracker report the same tracks? (v0.3a)

Run with the PROJECT venv from the repository root, after
``examples/export_detections.py`` (Python side) and ``track_detections``
(C++ side, in Ubuntu) for the same runs:

    python examples/compare_parity.py data/carla/c4/run1 data/carla/c4/run4 \
        data/carla/c4/run5

Per run: same number of track rows, same track IDs in every row, largest
difference in position and velocity, and MOTA / IDF1 / IDSW of BOTH track
sets scored against the CARLA truth exactly like examples/carla_mot.py.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import LidarDetectorConfig
from sentinel_x.mot import ClearMot
from sentinel_x.parity import read_detections, read_tracks

if len(sys.argv) < 2:
    sys.exit("usage: python examples/compare_parity.py <run> [<run> ...]")
parity = Path("results") / "parity"
r_max = LidarDetectorConfig().r_max


def score(run, frames, rows):
    by_t = defaultdict(list)
    for t, i, x, y, _, _ in rows:
        by_t[t].append((i, x, y))
    m = ClearMot()
    for t, _ in frames:
        truth = [b for b in run.truth(t) if np.hypot(b.x, b.y) <= r_max]
        hyp = by_t.get(t, [])
        m.update([b.actor_id for b in truth], [b.corners().mean(axis=0) for b in truth],
                 [h[0] for h in hyp], [h[1:] for h in hyp])  # fmt: skip
    return m


all_same = True
for folder in sys.argv[1:]:
    run = SensorRun(folder)
    name = run.folder.name
    frames = read_detections(parity / f"{name}_detections.txt")
    py = read_tracks(parity / f"{name}_tracks_python.txt")
    cpp_file = parity / f"{name}_tracks_cpp.txt"
    if not cpp_file.is_file():
        sys.exit(f"{cpp_file} not found: run build/cpp/track_detections in Ubuntu first")
    cpp = read_tracks(cpp_file)
    same_ids = len(py) == len(cpp) and all(a[:2] == b[:2] for a, b in zip(py, cpp, strict=True))
    diff = (np.abs(np.array(py)[:, 2:] - np.array(cpp)[:, 2:]).max(axis=0)
            if same_ids and py else np.full(4, np.nan))  # fmt: skip
    all_same &= same_ids
    m_py, m_cpp = score(run, frames, py), score(run, frames, cpp)
    print(f"{name}: rows Python {len(py)} / C++ {len(cpp)}, same IDs in every row: {same_ids}")
    print(f"  largest difference: position {max(diff[0], diff[1]):.2e} m, "
          f"velocity {max(diff[2], diff[3]):.2e} m/s")  # fmt: skip
    for label, m in (("Python", m_py), ("C++   ", m_cpp)):
        print(f"  {label} MOTA {m.mota:6.1%}  IDF1 {m.idf1:6.1%}  IDSW {m.idsw:3d}")
print("\nPARITY OK: C++ = Python on every run" if all_same else "\nPARITY FAILED: see above")
