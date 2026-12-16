"""Final, paired comparison of two FROZEN trackers on the same runs (T13c).

Run with the PROJECT venv from the repository root, on TEST runs:

    python examples/compare_trackers.py data/carla/background \
        data/carla/run10 data/carla/run11 data/carla/run12

Unlike tune_tracker.py this is allowed on test runs, because nothing is
chosen here: both settings were fixed before the test runs were recorded.
It answers one question: on the SAME detections, how much does the T13c
tracker change things compared with the T13b tracker? Runs differ a lot
from each other, so comparing different runs (seeds 7-9 vs 10-12) cannot
answer that; a paired comparison can.

T13d adds IDF1: did the T13c changes (longer coasting, second matching
round) make cars keep their identity for LONGER, even though the number
of identity switches went up on 4 of 6 runs?
"""

import sys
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
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker

TRACKERS = {
    "T13b tracker": replace(MotConfig(), max_misses=5, report_misses=None, second_gate_m=None),
    "T13c tracker (default)": MotConfig(),
}


def score(run, c, background, config):
    tracker, m = MultiTargetTracker(config), ClearMot()
    for k in range(0, len(run), 2):
        frame = run.frame(k)
        dets = detect_cars(run.lidar_points(frame), c, background)
        det_xy = np.array([[d.x, d.y] for d in dets]).reshape(-1, 2)
        confirmed = tracker.step(frame.t_s, det_xy)
        boxes = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= c.r_max]
        m.update([b.actor_id for b in boxes], [b.corners().mean(axis=0) for b in boxes],
                 [x.track_id for x in confirmed], [x.x[:2] for x in confirmed])  # fmt: skip
    frames = len(range(0, len(run), 2))
    return m.mota, m.fp / frames, m.idsw, m.idf1


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: python examples/compare_trackers.py data/carla/<empty run> <run> ...")
    empty = SensorRun(argv[1])
    empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
    c = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
    background = LidarBackground.build(iter(empty_frames), c)
    print(f"{'run':8s}" + "".join(f"  {name:>32s}" for name in TRACKERS) + "   change")
    print(f"{'':8s}" + "   MOTA  ghosts/frame  IDSW   IDF1" * len(TRACKERS) + "     MOTA    IDF1")
    diffs, id_diffs = [], []
    for folder in argv[2:]:
        run = SensorRun(folder)
        res = [score(run, c, background, cfg) for cfg in TRACKERS.values()]
        cells = "".join(f"  {m:5.1%}  {g:12.2f}  {s:4d}  {i:5.1%}" for m, g, s, i in res)
        diffs.append(res[1][0] - res[0][0])
        id_diffs.append(res[1][3] - res[0][3])
        print(f"{Path(folder).name:8s}{cells}   {diffs[-1]:+6.1%}  {id_diffs[-1]:+6.1%}")
    for name, d in (("MOTA", diffs), ("IDF1", id_diffs)):
        better = sum(x > 0 for x in d)
        print(f"mean {name} change (T13c - T13b), paired: {np.mean(d):+.1%} "
              f"(min {min(d):+.1%}, max {max(d):+.1%}, "
              f"better on {better} of {len(d)} runs)")  # fmt: skip


if __name__ == "__main__":
    main(sys.argv)
