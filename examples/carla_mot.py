"""Track every car the roadside lidar sees, with no oracle (T13).

Run with the PROJECT venv from the repository root (needs the viz extra):

    python examples/carla_mot.py data/carla/run1 data/carla/background

Pipeline per lidar frame (10 Hz): background removal and clustering (T12)
-> detections -> multi-target tracker (gating, Hungarian assignment, track
confirmation and deletion). Nothing tells the tracker which detection is
which car.

Scored against the TRUE cars within 60 m with CLEAR MOT (2 m threshold):

* detector alone: what share of cars has a detection in a given frame,
* tracker: MOTA, MOTP, recall, ghosts (FP), identity switches,
  IDF1 (for how much of the time each car kept ONE track, T13d),
* both also for the "visible" cars only (at least 5 lidar points on them),
  because no sensor can see a car hidden behind a building.

Saves results/carla_mot.png.
"""

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker

if len(sys.argv) < 3:
    sys.exit("usage: python examples/carla_mot.py data/carla/<run> data/carla/<empty run>")
run, empty = SensorRun(sys.argv[1]), SensorRun(sys.argv[2])
empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
# all heights are measured from the road, found in the empty recording (T13b)
det_config = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
background = LidarBackground.build(iter(empty_frames), det_config)
tracker = MultiTargetTracker(MotConfig())
track_metrics, det_metrics = ClearMot(), ClearMot()
visible_total = visible_tracked = visible_detected = 0
truth_paths: dict[int, list[np.ndarray]] = {}


def inside(points_xy, box):
    poly = box.corners()
    edges = np.roll(poly, -1, axis=0) - poly
    rel = points_xy[:, None, :] - poly[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return np.all(cross >= 0, axis=1)


for k in range(0, len(run), 2):
    frame = run.frame(k)
    pts = run.lidar_points(frame)
    dets = detect_cars(pts, det_config, background)
    det_xy = np.array([[d.x, d.y] for d in dets]).reshape(-1, 2)
    confirmed = tracker.step(frame.t_s, det_xy)

    boxes = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= det_config.r_max]
    ids = [b.actor_id for b in boxes]
    centres = [b.corners().mean(axis=0) for b in boxes]
    for i, c in zip(ids, centres, strict=True):
        truth_paths.setdefault(i, []).append(c)
    z = pts[:, 2] - det_config.ground_z
    useful = pts[(z >= det_config.z_min) & (z <= det_config.z_max)]
    visible = {b.actor_id for b in boxes if inside(useful[:, :2], b).sum() >= 5}

    tracked = track_metrics.update(
        ids, centres, [t.track_id for t in confirmed], [t.x[:2] for t in confirmed]
    )
    # the detector has no identities: score each frame on its own, then add up
    one = ClearMot()
    detected = one.update(ids, centres, list(range(len(dets))), det_xy)
    for name in ("gt", "fn", "fp", "matches", "distance_sum"):
        setattr(det_metrics, name, getattr(det_metrics, name) + getattr(one, name))
    visible_total += len(visible)
    visible_tracked += len(visible & set(tracked))
    visible_detected += len(visible & set(detected))

frames = len(range(0, len(run), 2))
m, d = track_metrics, det_metrics
confirmed_tracks = [t for t in tracker.all_tracks if t.confirmed]
print(f"run: {run.folder.as_posix()}, {frames} lidar frames at 10 Hz, background removed")
print(f"road height in the rig frame: {det_config.ground_z:+.2f} m")
print(f"true cars within 60 m: {m.gt} car-frames, {len(truth_paths)} different cars")
print()
print("                          detector alone    tracker")
print(f"recall, all cars          {d.recall:6.1%}           {m.recall:6.1%}")
print(
    f"recall, visible cars      {visible_detected / visible_total:6.1%}           "
    f"{visible_tracked / visible_total:6.1%}"
)
print(f"ghosts per frame          {d.fp / frames:6.2f}           {m.fp / frames:6.2f}")
print(f"position error (MOTP)     {d.motp:6.2f} m         {m.motp:6.2f} m")
print()
print(f"tracker MOTA:             {m.mota:6.1%}  (1 - (missed + ghosts + id switches) / cars)")
print(f"identity switches:        {m.idsw}")
print(f"tracker IDF1:             {m.idf1:6.1%}  (share of car-frames on the car's ONE main track)")
print(f"  ID recall / precision:  {m.idr:6.1%} / {m.idp:.1%}")
print(f"confirmed tracks started: {len(confirmed_tracks)} (for {len(truth_paths)} cars)")

fig, ax = plt.subplots(figsize=(9, 9))
for path in truth_paths.values():
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], color="0.75", lw=4, solid_capstyle="round")
cmap = plt.get_cmap("tab20")
for trk in confirmed_tracks:
    p = np.array([x[:2] for _, x, _ in trk.history])
    ax.plot(p[:, 0], p[:, 1], lw=1.2, color=cmap(trk.track_id % 20))
    ax.annotate(str(trk.track_id), p[-1], fontsize=7, color=cmap(trk.track_id % 20))
ax.plot(0, 0, "b^", ms=10)
ax.set(xlim=(-60, 60), ylim=(-60, 60), xlabel="x (m)", ylabel="y (m)")
ax.set_title(f"true paths (grey) and confirmed tracks (colour), MOTA {m.mota:.0%}")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
fig.tight_layout()
out = Path("results") / "carla_mot.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=110)
print(f"saved {out.as_posix()}")
plt.show()
