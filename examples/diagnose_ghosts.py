"""Why does the lidar detector make ghosts and miss cars? (T13 follow-up)

Run with the PROJECT venv from the repository root, on DEV runs only
(run1, run4, run5; run2 and run3 are the held-out test set):

    python examples/diagnose_ghosts.py data/carla/background data/carla/run1 data/carla/run4

This is an evaluation script, so it may use the true car boxes. It repeats
the detector's steps (height band, background removal, grid clusters, size
check) so it can see every cluster, also the rejected ones, and sorts each
mistake into one cause:

Ghost (a detection more than 2 m from every true car centre):
* merged: one cluster covers two or more cars (queues, parking rows)
* split: an extra piece of a car that already has its own detection
* off-centre: the only detection on a car, but its centre is more than 2 m
  from the car's centre (long vehicle or only one side visible)
* near a car: within 5 m of a car, but its points are outside the box
* no car nearby: clutter or background the filter did not remove

Miss (a VISIBLE car, at least 5 lidar points in its box, with no detection
within 2 m):
* background filter: the filter removed the car's points
* merged: its points are in a cluster together with another car
* off-centre: it has a detection, but more than 2 m away (same as above)
* rejected: too long / too wide / too short / too few points / too low
* other: e.g. the detection was paired with a neighbouring car

Saves results/ghost_diagnosis.png (ghost positions by cause).
"""

import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    _band,
    detect_cars,
    estimate_ground_z,
    fit_box,
    grid_clusters,
)
from sentinel_x.mot import ClearMot

THRESHOLD = 2.0  # same as the CLEAR MOT threshold in carla_mot.py
MARGIN = 0.3  # m added around each true box when asking "is this point on the car?"


def inside(xy, box, margin=0.0):
    """Points inside the (optionally enlarged) true box."""
    poly = box.corners()
    centre = poly.mean(axis=0)
    if margin:
        half = np.array([box.length / 2, box.width / 2])
        poly = centre + (poly - centre) * (half + margin) / half
    edges = np.roll(poly, -1, axis=0) - poly
    rel = xy[:, None, :] - poly[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return np.all(cross >= 0, axis=1)


def reject_reason(obj, c):
    """Why the detector drops this cluster, or None if it keeps it."""
    if len(obj) < c.min_points:
        return "rejected: too few points"
    if obj[:, 2].max() - c.ground_z < c.min_height:
        return "rejected: too low"
    _, _, length, width, _ = fit_box(obj[:, :2])
    if length > c.max_length:
        return "rejected: too long"
    if width > c.max_width:
        return "rejected: too wide"
    if length < c.min_length:
        return "rejected: too short"
    return None


def diagnose(run, background, c, ghosts, misses, ghost_xy, vehicle_types):
    frames = 0
    for k in range(0, len(run), 2):
        frames += 1
        frame = run.frame(k)
        raw = run.lidar_points(frame)
        band = _band(raw, c)
        kept = band[~background.contains(band)]
        labels = grid_clusters(kept[:, :2], c.cell)
        n_clusters = labels.max() + 1 if len(labels) else 0
        clusters = [kept[labels == i] for i in range(n_clusters)]
        reasons = [reject_reason(obj, c) for obj in clusters]
        accepted = [i for i, r in enumerate(reasons) if r is None]
        centres = np.array([fit_box(clusters[i][:, :2])[:2] for i in accepted]).reshape(-1, 2)
        # the copy of the detector must give exactly the detector's answer
        assert len(accepted) == len(detect_cars(raw, c, background))

        boxes = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= c.r_max]
        box_centres = np.array([b.corners().mean(axis=0) for b in boxes]).reshape(-1, 2)
        # owners[i] = boxes that hold at least 3 points and 20 % of cluster i
        owners = []
        for obj in clusters:
            own = set()
            for j, b in enumerate(boxes):
                n = int(inside(obj[:, :2], b, MARGIN).sum())
                if n >= 3 and n >= 0.2 * len(obj):
                    own.add(j)
            owners.append(own)

        pairs = ClearMot(threshold=THRESHOLD).update(
            list(range(len(boxes))), box_centres, list(range(len(accepted))), centres
        )  # {box index: index into accepted}
        matched_det = set(pairs.values())
        dets_on_box = Counter(j for i in accepted for j in owners[i])

        for d, i in enumerate(accepted):
            if d in matched_det:
                continue
            own = owners[i]
            if len(own) >= 2:
                cause = "merged"
            elif len(own) == 1:
                (j,) = own
                cause = "split" if j in pairs or dets_on_box[j] > 1 else "off-centre"
                if cause == "off-centre":
                    vehicle_types[(run.folder.name, boxes[j].actor_id)] += 1
            elif len(boxes) and np.min(np.linalg.norm(box_centres - centres[d], axis=1)) < 5:
                cause = "near a car"
            else:
                cause = "no car nearby"
            ghosts[cause] += 1
            ghost_xy.setdefault(cause, []).append(centres[d])

        for j, b in enumerate(boxes):
            if j in pairs or inside(band[:, :2], b).sum() < 5:
                continue  # detected, or not visible
            on_car = [i for i in range(n_clusters) if j in owners[i]]
            if inside(kept[:, :2], b).sum() < 5:
                cause = "background filter"
            elif not on_car:
                cause = "other"
            else:
                main = max(on_car, key=lambda i: inside(clusters[i][:, :2], b).sum())
                if reasons[main] is not None:
                    cause = reasons[main]
                    if cause in ("rejected: too long", "rejected: too wide"):
                        cause += " (merged)" if len(owners[main]) >= 2 else ""
                elif len(owners[main]) >= 2:
                    cause = "merged"
                else:
                    cause = "off-centre"
            misses[cause] += 1
    return frames


def main(argv):
    if len(argv) < 3:
        sys.exit(
            "usage: python examples/diagnose_ghosts.py data/carla/<empty run> <run> [<run> ...]"
        )
    empty = SensorRun(argv[1])
    empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
    c = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
    background = LidarBackground.build(iter(empty_frames), c)
    ghosts, misses, vehicle_types = Counter(), Counter(), Counter()
    ghost_xy: dict[str, list[np.ndarray]] = {}
    frames = 0
    types = {}
    for folder in argv[2:]:
        run = SensorRun(folder)
        before = sum(ghosts.values()), sum(misses.values())
        n = diagnose(run, background, c, ghosts, misses, ghost_xy, vehicle_types)
        frames += n
        types.update(
            {
                (run.folder.name, int(k)): v.get("type_id", "?")
                for k, v in run.meta["vehicles"].items()
            }
        )
        g, m = sum(ghosts.values()) - before[0], sum(misses.values()) - before[1]
        print(
            f"{run.folder.as_posix()}: {n} frames, "
            f"{g / n:.2f} ghosts and {m / n:.2f} misses per frame"
        )

    print(f"\nGHOSTS, all runs ({sum(ghosts.values())} in {frames} frames)")
    for cause, n in ghosts.most_common():
        print(f"  {cause:32s} {n:6d}  {n / frames:5.2f}/frame  {n / sum(ghosts.values()):5.1%}")
    print(f"\nMISSED VISIBLE CARS, all runs ({sum(misses.values())} in {frames} frames)")
    for cause, n in misses.most_common():
        print(f"  {cause:32s} {n:6d}  {n / frames:5.2f}/frame  {n / sum(misses.values()):5.1%}")
    if vehicle_types:
        print("\nvehicles with off-centre detections (run, vehicle: frames)")
        for key, n in vehicle_types.most_common(8):
            print(f"  {key[0]:6s} {types.get(key, '?'):40s} {n:5d}")
    far = np.array(ghost_xy.get("no car nearby", [])).reshape(-1, 2)
    if len(far):
        cells = Counter(tuple(int(v) for v in 5 * np.floor(p / 5)) for p in far)
        print("\n'no car nearby' ghosts, busiest 5 m squares (x, y): count")
        for cell, n in cells.most_common(5):
            print(f"  {cell}: {n}")

    fig, ax = plt.subplots(figsize=(9, 9))
    colours = {
        "merged": "tab:red",
        "split": "tab:orange",
        "off-centre": "tab:purple",
        "near a car": "tab:blue",
        "no car nearby": "tab:green",
    }
    for cause, pts in ghost_xy.items():
        p = np.array(pts)
        ax.scatter(
            p[:, 0], p[:, 1], s=6, alpha=0.5, color=colours[cause], label=f"{cause} ({len(p)})"
        )
    ax.plot(0, 0, "b^", ms=10)
    ax.set(xlim=(-60, 60), ylim=(-60, 60), xlabel="x (m)", ylabel="y (m)")
    ax.set_title("where the detector's ghosts are, by cause")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out = Path("results") / "ghost_diagnosis.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"\nsaved {out.as_posix()}")
    plt.show()


if __name__ == "__main__":
    main(sys.argv)
