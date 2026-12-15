"""Try a few tracker settings on the DEV runs and compare (T13c).

Run with the PROJECT venv from the repository root:

    python examples/tune_tracker.py data/carla/background \
        data/carla/run1 data/carla/run4 data/carla/run5

DEV runs only. run2/run3 (T13 test) and run7-9 (T13b test) are refused.
The chosen setting is scored once on fresh test runs (seeds 10 to 12).

The detector is fixed (T13b defaults, road height from the empty run), so
its detections are computed once per frame and every tracker setting sees
exactly the same input. Rows change the tracker one step at a time, based
on tracker_diagnosis: report only fresh tracks, coast longer internally,
second matching round, then two extra variations.

Rule, fixed before running: the highest mean MOTA over the dev runs wins.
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
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker

TEST_RUNS = ("run2", "run3", "run7", "run8", "run9")
# the T13/T13b tracker, written out so the table stays the same when defaults change
BASE = replace(MotConfig(), max_misses=5, report_misses=None, second_gate_m=None)
R1 = replace(BASE, report_misses=1)
SETTINGS = {
    "T13b tracker (default)": BASE,
    "report fresh only (R1)": R1,
    "R1 + coast 15": replace(R1, max_misses=15),
    "R1 + coast 15 + 2nd gate 3 m": replace(R1, max_misses=15, second_gate_m=3.0),
    "R1 + coast 20 + 2nd gate 4 m": replace(R1, max_misses=20, second_gate_m=4.0),
    "R1 + coast 15 + 2nd 3 m + confirm 4": replace(
        R1, max_misses=15, second_gate_m=3.0, confirm_hits=4
    ),
    "R1 + coast 15 + 2nd 3 m + q 3": replace(R1, max_misses=15, second_gate_m=3.0, q=3.0),
    "R0 + coast 15 + 2nd gate 3 m": replace(
        BASE, report_misses=0, max_misses=15, second_gate_m=3.0
    ),
}


def load(run, c, background):
    """Per lidar frame: (t, detections (K, 2), true car ids, true centres)."""
    frames = []
    for k in range(0, len(run), 2):
        frame = run.frame(k)
        dets = detect_cars(run.lidar_points(frame), c, background)
        det_xy = np.array([[d.x, d.y] for d in dets]).reshape(-1, 2)
        boxes = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= c.r_max]
        centres = [b.corners().mean(axis=0) for b in boxes]
        frames.append((frame.t_s, det_xy, [b.actor_id for b in boxes], centres))
    return frames


def evaluate(frames, config):
    tracker = MultiTargetTracker(config)
    m = ClearMot()
    for t, det_xy, ids, centres in frames:
        confirmed = tracker.step(t, det_xy)
        m.update(ids, centres, [x.track_id for x in confirmed], [x.x[:2] for x in confirmed])
    tracks = sum(1 for trk in tracker.all_tracks if trk.confirmed)
    return {"mota": m.mota, "recall": m.recall, "ghosts": m.fp / len(frames), "idsw": m.idsw,
            "tracks": tracks}  # fmt: skip


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: python examples/tune_tracker.py data/carla/<empty run> <dev run> ...")
    for folder in argv[2:]:
        if Path(folder).name in TEST_RUNS:
            sys.exit(f"{Path(folder).name} is test data: do not tune on it")
    empty = SensorRun(argv[1])
    empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
    c = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
    background = LidarBackground.build(iter(empty_frames), c)
    data = {Path(f).name: load(SensorRun(f), c, background) for f in argv[2:]}
    names = list(data)
    print(f"road height {c.ground_z:+.2f} m; detections computed once for {', '.join(names)}")
    head = "".join(f"  {n:>27s}" for n in names)
    print(f"\n{'setting':38s}{head}   mean MOTA")
    sub = f"  {'MOTA':>5s} {'recal':>5s} {'ghost':>5s} {'IDSW':>4s} {'trk':>4s}"
    print(f"{'':38s}" + sub * len(names))
    for label, config in SETTINGS.items():
        start = time.time()
        scores = [evaluate(data[n], config) for n in names]
        cells = "".join(
            f"  {s['mota']:5.1%} {s['recall']:5.1%} {s['ghosts']:5.2f} {s['idsw']:4d} "
            f"{s['tracks']:4d}"
            for s in scores
        )
        mean = np.mean([s["mota"] for s in scores])
        print(f"{label:38s}{cells}   {mean:6.1%}   ({time.time() - start:.0f} s)")
    print(
        "\nrecall = all true cars within 60 m (tracker); ghosts per frame; trk = confirmed tracks"
    )


if __name__ == "__main__":
    main(sys.argv)
