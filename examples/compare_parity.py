"""Do the C++ (or ROS 2) and the Python tracker report the same tracks? (v0.3a, v0.3c)

Run with the PROJECT venv from the repository root, after
``examples/export_detections.py`` (Python side) and ``track_detections``
(C++ side, in Ubuntu) for the same runs:

    python examples/compare_parity.py data/carla/c4/run1 data/carla/c4/run4 \
        data/carla/c4/run5

With ``--other ros`` it compares the tracks written by the ROS 2 pipeline
(``results/parity/<run>_tracks_ros.txt``, v0.3c) instead of the C++ ones.
ROS time stamps are whole nanoseconds, so times are compared to 1e-6 s.

Per run: same number of track rows, same track IDs in every row, largest
difference in position and velocity, and MOTA / IDF1 / IDSW of BOTH track
sets scored against the CARLA truth exactly like examples/carla_mot.py.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import LidarDetectorConfig
from sentinel_x.mot import ClearMot
from sentinel_x.parity import read_detections, read_tracks

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("runs", nargs="+")
p.add_argument("--other", choices=["cpp", "ros"], default="cpp")
args = p.parse_args()
label = {"cpp": "C++", "ros": "ROS 2"}[args.other]
parity = Path("results") / "parity"
r_max = LidarDetectorConfig().r_max


def score(run, frames, rows):
    by_t = defaultdict(list)
    for t, i, x, y, _, _ in rows:
        by_t[round(t, 6)].append((i, x, y))
    m = ClearMot()
    for t, _ in frames:
        truth = [b for b in run.truth(t) if np.hypot(b.x, b.y) <= r_max]
        hyp = by_t.get(round(t, 6), [])
        m.update([b.actor_id for b in truth], [b.corners().mean(axis=0) for b in truth],
                 [h[0] for h in hyp], [h[1:] for h in hyp])  # fmt: skip
    return m


all_same = True
for folder in args.runs:
    run = SensorRun(folder)
    name = run.folder.name
    frames = read_detections(parity / f"{name}_detections.txt")
    py = read_tracks(parity / f"{name}_tracks_python.txt")
    cpp_file = parity / f"{name}_tracks_{args.other}.txt"
    if not cpp_file.is_file():
        raise SystemExit(f"{cpp_file} not found: run the {label} tracker first")
    cpp = read_tracks(cpp_file)
    same_ids = len(py) == len(cpp) and all(
        a[1] == b[1] and abs(a[0] - b[0]) < 1e-6 for a, b in zip(py, cpp, strict=True)
    )
    diff = (np.abs(np.array(py)[:, 2:] - np.array(cpp)[:, 2:]).max(axis=0)
            if same_ids and py else np.full(4, np.nan))  # fmt: skip
    all_same &= same_ids
    m_py, m_cpp = score(run, frames, py), score(run, frames, cpp)
    print(f"{name}: rows Python {len(py)} / {label} {len(cpp)}, same IDs in every row: {same_ids}")
    print(f"  largest difference: position {max(diff[0], diff[1]):.2e} m, "
          f"velocity {max(diff[2], diff[3]):.2e} m/s")  # fmt: skip
    for who, m in (("Python", m_py), (label, m_cpp)):
        print(f"  {who:6s} MOTA {m.mota:6.1%}  IDF1 {m.idf1:6.1%}  IDSW {m.idsw:3d}")
print(f"\nPARITY OK: {label} = Python on every run" if all_same else "\nPARITY FAILED: see above")
