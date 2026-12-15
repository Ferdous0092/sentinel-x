"""How good are the lidar car detections? (T12)

Run with the PROJECT venv from the repository root (needs the viz extra):

    python examples/lidar_detections.py data/carla/run1
    python examples/lidar_detections.py data/carla/run1 data/carla/background

The optional second folder is a recording of the same street WITHOUT cars
(``carla_record_sensors.py --vehicles 0``). Its static points (walls, poles,
parked scenery) are then removed before clustering, and both versions are
reported side by side.

The detector runs on every 2nd tick (10 Hz, a typical lidar rate).
Detections are matched to the TRUE cars (nearest box centre within 3 m):

* recall: share of true cars that were detected, for all cars and for the
  cars the lidar can actually see (at least 5 points on them; the rest are
  hidden behind buildings or other cars),
* precision: share of detections that are real cars,
* position error split into RADIAL (towards/away from the pole) and
  SIDEWAYS, per range band. The lidar sees only the near side of a car, so
  a negative radial bias is expected. These numbers become the tracker's
  lidar noise R in T13 instead of the made-up 0.15 m.

Saves results/lidar_detections.png.
"""

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from sentinel_x.carla_sensors import SensorRun, TruthBox
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)

if len(sys.argv) < 2:
    sys.exit("usage: python examples/lidar_detections.py data/carla/<run> [data/carla/<empty run>]")
run = SensorRun(sys.argv[1])
config = LidarDetectorConfig()
empty = SensorRun(sys.argv[2]) if len(sys.argv) > 2 else None
if empty is not None:
    # all heights are measured from the road, found in the empty recording (T13b)
    empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
    config = replace(config, ground_z=estimate_ground_z(empty_frames))
GATE = 3.0
BANDS = ((0, 15), (15, 30), (30, 60))
SHOW = len(run) // 2 - (len(run) // 2) % 2


def inside(points_xy, box):
    poly = box.corners()
    edges = np.roll(poly, -1, axis=0) - poly
    rel = points_xy[:, None, :] - poly[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return np.all(cross >= 0, axis=1)


def match(dets, centres):
    """Greedy nearest-first matching within GATE metres: list of (det, truth) pairs."""
    if not dets or len(centres) == 0:
        return []
    d = np.array([[det.x, det.y] for det in dets])
    dist = np.linalg.norm(d[:, None, :] - centres[None, :, :], axis=2)
    pairs, used_d, used_t = [], set(), set()
    for i, j in zip(*np.unravel_index(np.argsort(dist, axis=None), dist.shape), strict=True):
        if dist[i, j] > GATE:
            break
        if i in used_d or j in used_t:
            continue
        pairs.append((int(i), int(j)))
        used_d.add(i)
        used_t.add(j)
    return pairs


def evaluate(background):
    """Counts, errors and the frame to plot, for one detector setting."""
    n = dict(true=0, visible=0, hit=0, hit_visible=0, det=0, true_pos=0)
    errors, shown = [], None
    for k in range(0, len(run), 2):
        frame = run.frame(k)
        pts = run.lidar_points(frame)
        dets = detect_cars(pts, config, background)
        boxes = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= config.r_max]
        centres = np.array([b.corners().mean(axis=0) for b in boxes]).reshape(-1, 2)
        z = pts[:, 2] - config.ground_z
        useful = pts[(z >= config.z_min) & (z <= config.z_max)]
        visible = np.array([inside(useful[:, :2], b).sum() >= 5 for b in boxes], dtype=bool)
        pairs = match(dets, centres)
        hit = np.zeros(len(boxes), dtype=bool)
        for i, j in pairs:
            hit[j] = True
            c = centres[j]
            rng = float(np.hypot(*c))
            radial = c / rng
            err = np.array([dets[i].x, dets[i].y]) - c
            errors.append((rng, float(err @ radial), float(err @ [-radial[1], radial[0]])))
        n["true"] += len(boxes)
        n["visible"] += int(visible.sum())
        n["hit"] += int(hit.sum())
        n["hit_visible"] += int((hit & visible).sum())
        n["det"] += len(dets)
        n["true_pos"] += len(pairs)
        if k == SHOW:
            used = useful if background is None else useful[~background.contains(useful)]
            shown = (k, used, dets, boxes)
    return n, np.array(errors).reshape(-1, 3), shown


def share(a, b):
    return f"{a / b:5.1%}" if b else "  n/a"


def report(title, n, e):
    print(f"\n{title}")
    print(f"  recall, all cars:      {share(n['hit'], n['true'])}  ({n['hit']} of {n['true']})")
    print(
        f"  recall, visible cars:  {share(n['hit_visible'], n['visible'])}  "
        f"({n['hit_visible']} of {n['visible']})"
    )
    print(
        f"  precision:             {share(n['true_pos'], n['det'])}  "
        f"({n['true_pos']} of {n['det']} detections)"
    )
    print("  position error of matched detections (m):")
    print("    range       n    radial bias  radial std  sideways std")
    for lo, hi in BANDS:
        sel = e[(e[:, 0] >= lo) & (e[:, 0] < hi)]
        if len(sel) < 2:
            print(f"    {lo:2d}-{hi:2d} m  {len(sel):5d}    (too few)")
            continue
        print(
            f"    {lo:2d}-{hi:2d} m  {len(sel):5d}    {sel[:, 1].mean():+6.2f}      "
            f"{sel[:, 1].std():6.2f}      {sel[:, 2].std():6.2f}"
        )


print(
    f"run: {run.folder.as_posix()}, {len(run) // 2} lidar frames at 10 Hz, "
    f"cars within {config.r_max:.0f} m"
)
n, e, shown = evaluate(None)
report("without background removal", n, e)
if empty is not None:
    background = LidarBackground.build(iter(empty_frames), config)
    print(f"\nbackground: {len(background)} grid squares from {empty.folder.as_posix()}")
    n, e, shown = evaluate(background)
    report("with background removal", n, e)

fig, (ax, ax_err) = plt.subplots(1, 2, figsize=(15, 7))
k, pts, dets, boxes = shown
ax.scatter(pts[:, 0], pts[:, 1], s=1, c="0.6")
for b in boxes:
    ax.add_patch(Polygon(b.corners(), closed=True, fill=False, ec="black", lw=1))
for d in dets:
    box = TruthBox(0, d.x, d.y, d.yaw_deg, 0, 0, d.length, d.width, (0.0, 0.0))
    ax.add_patch(Polygon(box.corners(), closed=True, fill=False, ec="red", lw=1.2))
ax.plot(0, 0, "b^", ms=10)
ax.set(xlim=(-60, 60), ylim=(-60, 60), xlabel="x (m)", ylabel="y (m)")
ax.set_title(f"tick {k}: points used, true cars (black), lidar detections (red)")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
if len(e):
    ax_err.scatter(e[:, 0], e[:, 1], s=3, label="radial (+ = away from pole)")
    ax_err.scatter(e[:, 0], e[:, 2], s=3, label="sideways")
    ax_err.legend()
ax_err.axhline(0, color="k", lw=0.8)
ax_err.set(xlabel="range to the car (m)", ylabel="detection - truth (m)")
ax_err.set_title("position error of matched detections")
ax_err.grid(alpha=0.3)
fig.tight_layout()
out = Path("results") / "lidar_detections.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=110)
print(f"saved {out.as_posix()}")
plt.show()
