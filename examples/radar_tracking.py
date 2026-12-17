"""Does the radar's speed make the lidar tracks better? (T15b)

Run with the PROJECT venv from the repository root, on DEV runs:

    python examples/radar_tracking.py data/carla/c4/background \
        data/carla/c4/run1 data/carla/c4/run4 data/carla/c4/run5

Every row uses the SAME lidar detector (T13b) and the SAME tracker (T13c);
the radar only adds a range-rate update to tracks that already exist
(``sentinel_x.radar_tracking``):

    lidar only        the T13c pipeline, the baseline
    + radar 10 Hz     radar frames from the lidar ticks only
    + radar 20 Hz     every radar frame (the radar runs at 20 Hz)

Printed per row: MOTA, IDF1, IDSW and the VELOCITY error of the reported
tracks against the true car velocity (root mean square, m/s), for all
matched cars and for cars inside the radar's field of view. Up to now no
script measured track velocity; this is the quantity the radar should help.

Rule written down BEFORE running: a radar row passes if its mean dev
velocity RMSE is lower than the baseline AND its mean dev MOTA is at most
0.5 points lower. Of the passing rows the lower velocity RMSE wins; if the
two are within 5 % of each other the 10 Hz row wins (less work). If no row
passes, the radar update stays off. Then the winner and the baseline are
run once on the fresh test seeds 16, 17, 18 with --final (done; re-running
--final reproduces the published test table, it selects nothing).
"""

import argparse
import sys
from dataclasses import replace

import numpy as np

from sentinel_x.carla_sensors import SensorRun, to_rig
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker
from sentinel_x.radar_detection import RadarDetectorConfig, detect_moving
from sentinel_x.radar_tracking import radar_update
from sentinel_x.seeds import USED_TEST_SEEDS

ROWS = {"lidar only": None, "+ radar 10 Hz": 2, "+ radar 20 Hz": 1}  # radar every n ticks
FINAL_SEEDS = {16, 17, 18}  # the T15b test set

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("empty")
p.add_argument("runs", nargs="+")
p.add_argument("--final", action="store_true", help="the once-only test on seeds 16-18")
args = p.parse_args()

empty = SensorRun(args.empty)
runs = [SensorRun(r) for r in args.runs]
for run in runs:
    seed = run.meta.get("seed")
    if seed in USED_TEST_SEEDS and seed not in FINAL_SEEDS:
        sys.exit(f"{run.folder}: seed {seed} was already used as a test seed")
    if (seed in FINAL_SEEDS) != args.final:
        sys.exit(f"{run.folder}: seed {seed}: use --final exactly for the test seeds 16-18")

empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
det_config = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
background = LidarBackground.build(iter(empty_frames), det_config)
radar_config = replace(RadarDetectorConfig(), ground_z=det_config.ground_z, r_max=det_config.r_max)


def radar_pose(run):
    """Radar position (x, y) and unit forward direction in the rig frame."""
    origin, ahead = to_rig(np.array([[0.0, 0, 0], [1.0, 0, 0]]), run.sensor_to_world("radar"),
                           run.rig_location)  # fmt: skip
    fwd = (ahead - origin)[:2]
    return origin[:2], fwd / np.linalg.norm(fwd)


def score(run, every, lidar_cache, radar_cache):
    tracker, m = MultiTargetTracker(MotConfig()), ClearMot()
    pos, fwd = radar_pose(run)
    half_fov = np.radians(float(run.meta["sensors"]["radar"].get("attributes", {})
                                .get("horizontal_fov", 60.0)) / 2)  # fmt: skip
    err_all, err_view = [], []
    used = 0
    for k in range(len(run) - len(run) % 2):
        if every is not None and k % every == 0:
            t = radar_cache[k][0]
            used += len(radar_update(tracker, t, radar_cache[k][1], pos))
        if k % 2:
            continue
        t, xy = lidar_cache[k]
        confirmed = tracker.step(t, xy)
        truth = [b for b in run.truth(t) if np.hypot(b.x, b.y) <= det_config.r_max]
        centres = [b.corners().mean(axis=0) for b in truth]
        ids = [tr.track_id for tr in confirmed]
        pairs = m.update([b.actor_id for b in truth], centres, ids, [tr.x[:2] for tr in confirmed])
        tracks = {tr.track_id: tr for tr in confirmed}
        for b in truth:
            if b.actor_id not in pairs:
                continue
            e = float(np.linalg.norm(tracks[pairs[b.actor_id]].x[2:] - [b.vx, b.vy]))
            err_all.append(e)
            rel = np.array([b.x, b.y]) - pos
            angle = np.arccos(np.clip(rel @ fwd / max(np.linalg.norm(rel), 1e-9), -1, 1))
            if angle <= half_fov:
                err_view.append(e)
    frames = len(range(0, len(run) - len(run) % 2, 2))
    rms = lambda e: float(np.sqrt(np.mean(np.square(e)))) if e else float("nan")  # noqa: E731
    return {"mota": m.mota, "idf1": m.idf1, "idsw": m.idsw, "v_all": rms(err_all),
            "v_view": rms(err_view), "radar": used / frames}  # fmt: skip


results = {name: [] for name in ROWS}
for run in runs:
    print(f"{run.folder.as_posix()}:")
    lidar_cache, radar_cache = {}, {}
    for k in range(len(run) - len(run) % 2):
        frame = run.frame(k)
        radar_cache[k] = (frame.t_s, detect_moving(run.radar_points(frame), frame.radar[:, 3],
                                                   radar_config))  # fmt: skip
        if k % 2 == 0:
            dets = detect_cars(run.lidar_points(frame), det_config, background)
            lidar_cache[k] = (frame.t_s, np.array([(d.x, d.y) for d in dets]).reshape(-1, 2))
    for name, every in ROWS.items():
        r = score(run, every, lidar_cache, radar_cache)
        results[name].append(r)
        print(f"  {name:14s} MOTA {r['mota']:6.1%}  IDF1 {r['idf1']:6.1%}  IDSW {r['idsw']:3d}  "
              f"velocity RMSE all {r['v_all']:.2f} m/s, in radar view {r['v_view']:.2f} m/s  "
              f"radar updates/frame {r['radar']:.2f}")  # fmt: skip

print("\nmean over runs:")
print(f"  {'':14s} {'MOTA':>7s} {'IDF1':>7s} {'IDSW':>6s} {'v all':>7s} {'v view':>7s}")
for name, rs in results.items():
    keys = ("mota", "idf1", "idsw", "v_all", "v_view")
    mean = {key: np.mean([r[key] for r in rs]) for key in keys}
    print(f"  {name:14s} {mean['mota']:7.1%} {mean['idf1']:7.1%} {mean['idsw']:6.1f} "
          f"{mean['v_all']:7.2f} {mean['v_view']:7.2f}")  # fmt: skip
if not args.final:
    print("\nrule: a radar row passes if mean velocity RMSE (all) < baseline and MOTA drops "
          "<= 0.5 points; lower velocity RMSE wins, within 5 % -> 10 Hz")  # fmt: skip
