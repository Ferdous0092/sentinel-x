"""Try a few lidar detector settings on the DEV runs and compare (T13b, round 2).

Run with the PROJECT venv from the repository root:

    python examples/tune_detector.py data/carla/background \
        data/carla/run1 data/carla/run4 data/carla/run5

DEV runs only (run1, run4, run5). run2 and run3 were the test set for T13 v1
and must not be used to choose settings. The chosen setting is scored once
on fresh test recordings (seeds 7 to 9) afterwards.

Round 1 showed the road is 0.6 m BELOW the rig origin, so every height
limit was 0.6 m too high. Round 2 measures the road height from the empty
recording (``estimate_ground_z``) and measures all heights from the road,
then adds the other changes one at a time on top of that.

For each setting and run: detector recall on visible cars, and the full
tracker's MOTA, ghosts per frame and identity switches (same scoring as
carla_mot.py). "Visible" now also uses heights above the ROAD (at least 5
points 0.3 to 2.5 m above the road inside the true box) for every row, so
all rows share the same denominator; it is not the same number as in
round 1.
"""

import sys
import time
from dataclasses import replace

import numpy as np

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker

BASE = LidarDetectorConfig()
T13 = replace(BASE, cell=0.5, max_length=7.5)  # the detector as it was in T12/T13


def settings(ground):
    g = replace(T13, ground_z=ground)
    return {
        "T13 (cell 0.5, L7.5, no ground fix)": T13,
        "round-1 best (no ground fix)": replace(
            T13, min_height=0.5, min_points=3, max_length=14.0, cell=0.75
        ),
        "G: ground fix only": g,
        "G + cell 0.75": replace(g, cell=0.75),
        "G + cell 0.75 + L14": replace(g, cell=0.75, max_length=14.0),
        "G + cell 0.75 + L14 + p3": replace(g, cell=0.75, max_length=14.0, min_points=3),
        "G + cell 1.0 + L14": replace(g, cell=1.0, max_length=14.0),
        "G + cell 1.0 + L14 + bg 0.5": replace(g, cell=1.0, max_length=14.0, background_cell=0.5),
        "G + cell 1.25 + L14 + bg 0.5": replace(g, cell=1.25, max_length=14.0, background_cell=0.5),
    }


def inside(points_xy, box):
    poly = box.corners()
    edges = np.roll(poly, -1, axis=0) - poly
    rel = points_xy[:, None, :] - poly[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return np.all(cross >= 0, axis=1)


def evaluate(frames, c, background):
    """frames: list of (t, points, boxes, visible ids). Returns a score dict."""
    tracker = MultiTargetTracker(MotConfig())
    trk, det = ClearMot(), ClearMot()
    vis_total = vis_det = 0
    for t, pts, boxes, visible in frames:
        dets = detect_cars(pts, c, background)
        det_xy = np.array([[d.x, d.y] for d in dets]).reshape(-1, 2)
        confirmed = tracker.step(t, det_xy)
        ids = [b.actor_id for b in boxes]
        centres = [b.corners().mean(axis=0) for b in boxes]
        trk.update(ids, centres, [x.track_id for x in confirmed], [x.x[:2] for x in confirmed])
        one = ClearMot()
        detected = one.update(ids, centres, list(range(len(dets))), det_xy)
        det.fp += one.fp
        vis_total += len(visible)
        vis_det += len(visible & set(detected))
    n = len(frames)
    return {
        "recall_vis": vis_det / max(vis_total, 1),
        "det_ghosts": det.fp / n,
        "mota": trk.mota,
        "trk_ghosts": trk.fp / n,
        "idsw": trk.idsw,
    }


def load(run, ground):
    """Read every lidar frame once; "visible" uses heights above the road."""
    frames = []
    for k in range(0, len(run), 2):
        frame = run.frame(k)
        pts = run.lidar_points(frame)
        boxes = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= BASE.r_max]
        z = pts[:, 2] - ground
        band = pts[(z >= BASE.z_min) & (z <= BASE.z_max)]
        visible = {b.actor_id for b in boxes if inside(band[:, :2], b).sum() >= 5}
        frames.append((frame.t_s, pts, boxes, visible))
    return frames


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: python examples/tune_detector.py data/carla/<empty run> <dev run> ...")
    empty = SensorRun(argv[1])
    empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
    runs = [SensorRun(f) for f in argv[2:]]
    for name in ("run2", "run3"):
        if any(r.folder.name == name for r in runs):
            sys.exit(f"{name} is held-out test data: do not tune on it")
    ground = estimate_ground_z(empty_frames)
    print(f"road height in the rig frame (from the empty run): {ground:+.2f} m")
    data = {r.folder.name: load(r, ground) for r in runs}
    names = list(data)
    head = "".join(f"  {n:>22s}" for n in names)
    print(f"\n{'setting':36s}{head}   mean MOTA")
    sub = f"  {'MOTA':>5s} {'recal':>5s} {'ghost':>5s} {'IDSW':>4s}"
    print(f"{'':36s}" + sub * len(names))
    backgrounds: dict[tuple[float, float], LidarBackground] = {}
    for label, c in settings(ground).items():
        start = time.time()
        key = (c.background_cell or c.cell, c.ground_z)
        if key not in backgrounds:
            backgrounds[key] = LidarBackground.build(iter(empty_frames), c)
        scores = [evaluate(data[n], c, backgrounds[key]) for n in names]
        cells = "".join(
            f"  {s['mota']:5.1%} {s['recall_vis']:5.1%} {s['trk_ghosts']:5.2f} {s['idsw']:4d}"
            for s in scores
        )
        mean = np.mean([s["mota"] for s in scores])
        print(f"{label:36s}{cells}   {mean:6.1%}   ({time.time() - start:.0f} s)")
    print(
        "\nMOTA, ghosts (per frame) and IDSW are for the tracker; recall = detector, visible cars."
    )


if __name__ == "__main__":
    main(sys.argv)
