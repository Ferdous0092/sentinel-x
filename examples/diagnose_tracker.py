"""Why does the tracker switch identities and add ghosts? (T13c)

Run with the PROJECT venv from the repository root, on DEV runs only
(run1, run4, run5):

    python examples/diagnose_tracker.py data/carla/background data/carla/run1 data/carla/run4

Evaluation script: it may use the true cars. It runs the detector and the
tracker exactly like carla_mot.py and, frame by frame, gives each tracker
mistake ONE cause:

Tracker ghost (a confirmed track more than 2 m from every unpaired car):
* coasting: the track got no detection this frame and is drifting on its
  predicted motion
* fed by a detector ghost: the track used a detection that is itself a ghost
* duplicate: the track used a detection of a car that is already paired
  with another track (the car has two tracks)
* lagging: the track used the car's own detection but is still more than
  2 m from the car (filter too slow or biased)

Identity switch (a car's track changed from the previous frame):
* old track lost: the old track was deleted. Split by what the car's
  detections did just before: "after a gap" (the car had no detection in
  the frame before) or "while detected" (gating / assignment lost it)
* swap with a neighbour: the old track now follows another car
* taken over: the old track still exists, but a second track won the car

Missed car (a car with no track within 2 m):
* no detection: the detector did not see it
* track not confirmed yet: detected, but its track is still tentative
* detected, no track near: detected, but no confirmed track within 2 m

For every switch it also records whether the car was STOPPED (< 1 m/s) and
how far its nearest neighbour was, to test the "queues" hypothesis.
Saves results/tracker_diagnosis.png (where the switches happen, by cause).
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
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker

THRESHOLD = 2.0


def pair_detections(centres, det_xy):
    """{detection index: car index} within THRESHOLD, one-to-one (Hungarian)."""
    pairs = ClearMot(threshold=THRESHOLD).update(
        list(range(len(centres))), centres, list(range(len(det_xy))), det_xy
    )
    return {d: g for g, d in pairs.items()}


def diagnose(run, background, c, out):
    tracker = MultiTargetTracker(MotConfig())
    metrics = ClearMot(threshold=THRESHOLD)
    was_detected: dict[int, bool] = {}
    undetected: dict[int, list[float]] = {}  # car id -> times it had no detection
    lifetimes: dict[int, list[float]] = {}
    frames = 0
    for k in range(0, len(run), 2):
        frames += 1
        frame = run.frame(k)
        dets = detect_cars(run.lidar_points(frame), c, background)
        det_xy = np.array([[d.x, d.y] for d in dets]).reshape(-1, 2)
        confirmed = tracker.step(frame.t_s, det_xy)
        for trk in confirmed:
            lifetimes.setdefault(trk.track_id, [frame.t_s, frame.t_s])[1] = frame.t_s

        boxes = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= c.r_max]
        ids = [b.actor_id for b in boxes]
        centres = np.array([b.corners().mean(axis=0) for b in boxes]).reshape(-1, 2)
        det_car = pair_detections(centres, det_xy)  # detection -> car index
        car_det = {g: d for d, g in det_car.items()}

        before = dict(metrics._last)  # car id -> track id of the previous frame
        pairs = metrics.update(
            ids, centres, [t.track_id for t in confirmed], [t.x[:2] for t in confirmed]
        )
        track_car = {h: g for g, h in pairs.items()}  # track id -> car id
        alive = {t.track_id for t in tracker.tracks}
        by_id = {t.track_id: t for t in tracker.tracks}
        index = {gid: g for g, gid in enumerate(ids)}

        # tracker ghosts
        for trk in confirmed:
            if trk.track_id in track_car:
                continue
            j = trk.last_detection
            if j is None:
                cause = "coasting"
            elif j not in det_car:
                cause = "fed by a detector ghost"
            elif ids[det_car[j]] in pairs:
                cause = "duplicate"
            else:
                cause = "lagging"
            out["ghost"][cause] += 1

        # identity switches
        for gid, hid in pairs.items():
            prev = before.get(gid)
            if prev is None or prev == hid:
                continue
            g = index[gid]
            if prev not in alive:
                old = next(t for t in tracker.finished if t.track_id == prev)
                last_hit = max((h[0] for h in old.history if h[2]), default=-1.0)
                gap = any(last_hit < tu < frame.t_s for tu in undetected.get(gid, []))
                cause = "old track lost after a gap" if gap else "old track lost while detected"
            elif prev in track_car:
                cause = "swap with a neighbour"
            else:
                cause = "taken over by a second track"
                if by_id[prev].last_detection is None:
                    cause += " (old one coasting)"
            out["idsw"][cause] += 1
            b = boxes[g]
            speed = float(np.hypot(b.vx, b.vy))
            others = np.delete(centres, g, axis=0)
            near = float(np.min(np.linalg.norm(others - centres[g], axis=1))) if len(others) else 99
            out["idsw_stopped"] += speed < 1.0
            out["idsw_close"] += near < 8.0
            out["idsw_xy"].setdefault(cause, []).append(centres[g])

        # missed cars
        tentative = {t.last_detection for t in tracker.tracks if not t.confirmed}
        for g, gid in enumerate(ids):
            if gid in pairs:
                continue
            if g not in car_det:
                cause = "no detection"
            elif car_det[g] in tentative:
                cause = "track not confirmed yet"
            else:
                cause = "detected, no track near"
            out["miss"][cause] += 1

        for g, gid in enumerate(ids):
            was_detected[gid] = g in car_det
            if g not in car_det:
                undetected.setdefault(gid, []).append(frame.t_s)
    out["tracks"] += len(lifetimes)
    out["short"] += sum(1 for a, b in lifetimes.values() if b - a < 2.0)
    out["cars"] += len(was_detected)
    out["idsw_total"] += metrics.idsw
    return frames


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: python examples/diagnose_tracker.py data/carla/<empty run> <dev run> ...")
    empty = SensorRun(argv[1])
    empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
    c = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
    background = LidarBackground.build(iter(empty_frames), c)
    out = {
        "ghost": Counter(),
        "idsw": Counter(),
        "miss": Counter(),
        "idsw_xy": {},
        "idsw_stopped": 0,
        "idsw_close": 0,
        "idsw_total": 0,
        "tracks": 0,
        "short": 0,
        "cars": 0,
    }
    frames = 0
    for folder in argv[2:]:
        if Path(folder).name in ("run2", "run3", "run7", "run8", "run9"):
            sys.exit(f"{Path(folder).name} is test data: do not diagnose or tune on it")
        run = SensorRun(folder)
        frames += diagnose(run, background, c, out)
        print(f"{run.folder.as_posix()}: done")

    def table(title, counts):
        total = sum(counts.values())
        print(f"\n{title} ({total} in {frames} frames)")
        for cause, n in counts.most_common():
            print(f"  {cause:42s} {n:6d}  {n / frames:5.2f}/frame  {n / max(total, 1):5.1%}")

    table("TRACKER GHOSTS", out["ghost"])
    table("IDENTITY SWITCHES", out["idsw"])
    n = max(out["idsw_total"], 1)
    print(f"  of these: car stopped (< 1 m/s) {out['idsw_stopped'] / n:5.1%}, ", end="")
    print(f"another car within 8 m {out['idsw_close'] / n:5.1%}")
    table("MISSED CARS", out["miss"])
    print(
        f"\nconfirmed tracks: {out['tracks']} for {out['cars']} cars; "
        f"{out['short']} of them ({out['short'] / max(out['tracks'], 1):.0%}) lived under 2 s"
    )

    fig, ax = plt.subplots(figsize=(9, 9))
    colours = ["tab:red", "tab:orange", "tab:purple", "tab:blue", "tab:green", "tab:brown"]
    for (cause, pts), col in zip(sorted(out["idsw_xy"].items()), colours, strict=False):
        p = np.array(pts)
        ax.scatter(p[:, 0], p[:, 1], s=10, alpha=0.6, color=col, label=f"{cause} ({len(p)})")
    ax.plot(0, 0, "b^", ms=10)
    ax.set(xlim=(-60, 60), ylim=(-60, 60), xlabel="x (m)", ylabel="y (m)")
    ax.set_title("where identity switches happen, by cause")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path = Path("results") / "tracker_diagnosis.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=110)
    print(f"\nsaved {path.as_posix()}")
    plt.show()


if __name__ == "__main__":
    main(sys.argv)
