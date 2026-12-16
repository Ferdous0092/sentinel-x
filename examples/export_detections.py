"""Export lidar detections for the C++ tracker and run the Python tracker on them (v0.3a).

Run with the PROJECT venv from the repository root (Windows PowerShell):

    python examples/export_detections.py data/carla/c4/background \
        data/carla/c4/run1 data/carla/c4/run4 data/carla/c4/run5

For every run it writes, in results/parity/:

* ``<run>_detections.txt``: the T13b lidar detections, one line per frame
  (format in ``sentinel_x.parity``), the input for BOTH trackers,
* ``<run>_tracks_python.txt``: what the Python tracker (T13c) reports.

Then, in Ubuntu, the C++ tracker reads the same detections:

    build/cpp/track_detections results/parity/run1_detections.txt \
        results/parity/run1_tracks_cpp.txt

and ``examples/compare_parity.py`` compares the two track files.
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import MotConfig, MultiTargetTracker
from sentinel_x.parity import write_detections, write_tracks

if len(sys.argv) < 3:
    sys.exit("usage: python examples/export_detections.py <empty run> <run> [<run> ...]")
empty = SensorRun(sys.argv[1])
empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
det_config = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
background = LidarBackground.build(iter(empty_frames), det_config)
out_dir = Path("results") / "parity"
out_dir.mkdir(parents=True, exist_ok=True)

for folder in sys.argv[2:]:
    run = SensorRun(folder)
    frames = []
    for k in range(0, len(run), 2):
        frame = run.frame(k)
        dets = detect_cars(run.lidar_points(frame), det_config, background)
        frames.append((frame.t_s, np.array([(d.x, d.y) for d in dets]).reshape(-1, 2)))
    tracker, rows = MultiTargetTracker(MotConfig()), []
    start = time.perf_counter()
    for t, dets in frames:
        for trk in tracker.step(t, dets):
            rows.append((t, trk.track_id, *(float(v) for v in trk.x)))
    seconds = time.perf_counter() - start
    name = run.folder.name
    write_detections(out_dir / f"{name}_detections.txt", frames)
    write_tracks(out_dir / f"{name}_tracks_python.txt", rows)
    n_dets = sum(len(d) for _, d in frames)
    print(f"{name}: {len(frames)} frames, {n_dets} detections, {len(rows)} track rows, "
          f"Python tracker {seconds * 1000:.1f} ms ({seconds * 1e6 / len(frames):.0f} us "
          f"per frame)")  # fmt: skip
