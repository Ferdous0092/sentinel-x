"""How well does the Doppler radar detector find moving cars? (T15)

Run with the PROJECT venv from the repository root, on DEV runs:

    python examples/radar_detections.py data/carla/c4/background \
        data/carla/c4/run1 data/carla/c4/run4 data/carla/c4/run5

1. Clutter check on the EMPTY street: how many returns are "moving" there?
   (Should be about zero: the pole does not move, so the world has zero
   Doppler speed.)
2. For each run, every 2nd tick (10 Hz, like the lidar): the true cars
   that are MOVING (>= 0.5 m/s), within 60 m and inside the radar's 60 deg
   field of view are paired with radar detections (Hungarian method,
   at most 3 m apart). Printed: recall by range, precision, position error
   along / across the line of sight, and the speed error.
3. The sign of CARLA's radar velocity is CHECKED, not assumed: the true
   range rate d(range)/dt = (position . velocity) / range is compared with
   +v and with -v; the better match is the convention.
"""

import sys
from dataclasses import replace

import numpy as np

from sentinel_x.association import hungarian
from sentinel_x.carla_sensors import SensorRun, to_rig
from sentinel_x.lidar_detection import LidarDetectorConfig, estimate_ground_z
from sentinel_x.radar_detection import RadarDetectorConfig, detect_moving

BANDS = [(0, 15), (15, 30), (30, 60)]
TEST_SEEDS = {2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}

if len(sys.argv) < 3:
    sys.exit("usage: python examples/radar_detections.py <empty run> <run> [<run> ...]")
empty = SensorRun(sys.argv[1])
runs = [SensorRun(r) for r in sys.argv[2:]]
for run in runs:
    if run.meta.get("seed") in TEST_SEEDS:
        sys.exit(f"{run.folder}: seed {run.meta['seed']} is a test seed; use dev runs 1, 4, 5")
empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
ground_z = estimate_ground_z(empty_frames)
r_max = LidarDetectorConfig().r_max
config = replace(RadarDetectorConfig(), ground_z=ground_z, r_max=r_max)

# --- 1. clutter on the empty street ------------------------------------------
moving = total = 0
for k in range(0, len(empty), 2):
    v = empty.frame(k).radar[:, 3]
    moving += int((np.abs(v) >= config.v_min).sum())
    total += len(v)
n_empty = len(range(0, len(empty), 2))
print(f"empty street: {total / n_empty:.0f} radar returns per frame, "
      f"{moving / n_empty:.2f} of them 'moving' (|v| >= {config.v_min} m/s)")  # fmt: skip


def radar_pose(run):
    """Radar position (x, y) and unit forward direction in the rig frame."""
    origin, ahead = to_rig(np.array([[0.0, 0, 0], [1.0, 0, 0]]), run.sensor_to_world("radar"),
                           run.rig_location)  # fmt: skip
    fwd = (ahead - origin)[:2]
    return origin[:2], fwd / np.linalg.norm(fwd)


half_fov = np.radians(float(runs[0].meta["sensors"]["radar"].get("attributes", {})
                            .get("horizontal_fov", 60.0)) / 2)  # fmt: skip
found = np.zeros(len(BANDS))
cars = np.zeros(len(BANDS))
n_dets = matched = 0
along, across, v_meas, rate_true = [], [], [], []
for run in runs:
    pos, fwd = radar_pose(run)
    for k in range(0, len(run), 2):
        frame = run.frame(k)
        dets = detect_moving(run.radar_points(frame), frame.radar[:, 3], config)
        n_dets += len(dets)
        truth = []
        for b in run.truth(frame.t_s):
            rel = np.array([b.x, b.y]) - pos
            rng = float(np.linalg.norm(rel))
            angle = np.arccos(np.clip(rel @ fwd / max(rng, 1e-9), -1, 1))
            if rng <= r_max and angle <= half_fov and np.hypot(b.vx, b.vy) >= config.v_min:
                truth.append((b, rel, rng))
        cost = np.full((len(truth), len(dets)), np.inf)
        for i, (b, _, _) in enumerate(truth):
            for j, d in enumerate(dets):
                dist = np.hypot(d.x - b.x, d.y - b.y)
                if dist <= 3.0:
                    cost[i, j] = dist
        pairs = dict(hungarian(cost))
        for i, (b, rel, rng) in enumerate(truth):
            band = next(n for n, (lo, hi) in enumerate(BANDS) if lo <= rng <= hi)
            cars[band] += 1
            if i not in pairs:
                continue
            found[band] += 1
            matched += 1
            d = dets[pairs[i]]
            u = rel / rng  # line of sight
            err = np.array([d.x - b.x, d.y - b.y])
            along.append(float(err @ u))
            across.append(float(err @ np.array([-u[1], u[0]])))
            v_meas.append(d.v)
            rate_true.append(float(np.array([b.vx, b.vy]) @ u))

frames = sum(len(range(0, len(r), 2)) for r in runs)
print(f"{len(runs)} run(s), {frames} frames, {n_dets / frames:.2f} radar detections per frame")
for n, (lo, hi) in enumerate(BANDS):
    rec = found[n] / cars[n] if cars[n] else float("nan")
    print(f"  recall, moving cars in view {lo:2d}-{hi:2d} m: {rec:6.1%}  "
          f"({int(found[n])}/{int(cars[n])})")  # fmt: skip
print(f"  recall, all moving cars in view:  {found.sum() / cars.sum():6.1%}")
print(f"  precision (detections that are a moving car): {matched / max(n_dets, 1):6.1%}")
if matched:
    along, across = np.array(along), np.array(across)
    v_meas, rate_true = np.array(v_meas), np.array(rate_true)
    print(f"  position error along the line of sight:  mean {along.mean():+.2f} m, "
          f"std {along.std():.2f} m")  # fmt: skip
    print(f"  position error across the line of sight: mean {across.mean():+.2f} m, "
          f"std {across.std():.2f} m")  # fmt: skip
    plus = np.abs(v_meas - rate_true)
    minus = np.abs(-v_meas - rate_true)
    sign = +1 if np.median(plus) <= np.median(minus) else -1
    err = sign * v_meas - rate_true
    sign_text = "+" if sign > 0 else "-"
    print(f"  CARLA velocity sign: v = {sign_text}d(range)/dt")
    print(f"  (median |error| {np.median(plus):.2f} m/s with +, "
          f"{np.median(minus):.2f} m/s with -)")  # fmt: skip
    print(f"  range-rate error: mean {err.mean():+.2f} m/s, std {err.std():.2f} m/s")
