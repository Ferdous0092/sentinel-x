"""Camera-lidar fusion before the tracker: does it help multi-car tracking? (T14c)

Run with the PROJECT venv from the repository root (camera + viz extras and
models/yolox_s.onnx, as in T14b), on DEV runs:

    python examples/fuse_detections.py data/carla/c4/background \
        data/carla/c4/run1 data/carla/c4/run4 data/carla/c4/run5

Every row below uses the SAME lidar detector (T13b) and the SAME tracker
(T13c); only what is fed to the tracker changes:

    lidar only          the T13c pipeline, the baseline
    fused, labels       lidar detections + camera class where matched;
                        positions identical, so MOTA must equal the baseline
                        (a sanity check) and it shows how many tracks get
                        a class
    + camera-only       also YOLOX boxes that no lidar detection explains,
                        placed by flat-ground ranging (FusionConfig)
    + ghost filter      drop lidar detections closer than 20 m that a
                        camera should see but did not confirm
    + both              camera-only and ghost filter together

Rule written down BEFORE running: the row with the highest mean MOTA over
the dev runs wins; if it is within 0.5 points of a simpler row, the simpler
one wins. Then the winner and the baseline are run ONCE on fresh test seeds
(16, 17, 18) with --final.

YOLOX results are cached in results/cache/ (first run of a recording takes
about 1-2 minutes per run on the CPU).
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.camera_detection import CameraDetection, YoloxDetector
from sentinel_x.carla_sensors import SensorRun
from sentinel_x.fusion import FusionConfig, fuse
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker

ROWS = {
    "lidar only": None,
    "fused, labels": FusionConfig(),
    "+ camera-only": FusionConfig(camera_only=True),
    "+ ghost filter": FusionConfig(drop_unconfirmed_m=20.0),
    "+ both": FusionConfig(camera_only=True, drop_unconfirmed_m=20.0),
}
SPENT_SEEDS = {2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15}  # test seeds already used
FINAL_SEEDS = {16, 17, 18}
LABELS = ["car", "motorcycle", "bus", "truck"]

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("empty")
p.add_argument("runs", nargs="+")
p.add_argument("--model", default="models/yolox_s.onnx")
p.add_argument("--final", action="store_true", help="the once-only test on seeds 16-18")
args = p.parse_args()

empty = SensorRun(args.empty)
runs = [SensorRun(r) for r in args.runs]
for run in runs:
    seed = run.meta.get("seed")
    if seed in SPENT_SEEDS:
        sys.exit(f"{run.folder}: seed {seed} was already used as a test seed")
    if (seed in FINAL_SEEDS) != args.final:
        sys.exit(f"{run.folder}: seed {seed}: use --final exactly for the test seeds 16-18")

empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
det_config = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
background = LidarBackground.build(iter(empty_frames), det_config)
detector = None


def yolox():
    global detector
    if detector is None:
        detector = YoloxDetector(args.model)
    return detector


def camera_boxes(run):
    """{tick: {camera: [CameraDetection]}} for every even tick, cached on disk."""
    cache = Path("results") / "cache" / (run.folder.as_posix().replace("/", "_") + "_yolox.npz")
    if cache.is_file():
        rows = np.load(cache)["rows"]
    else:
        print(f"  running YOLOX on {run.folder.as_posix()} (cached afterwards) ...")
        rows = []
        for k in range(0, len(run), 2):
            for name, path in run.frame(k).camera_paths.items():
                for d in yolox().detect(plt.imread(path)):
                    rows.append([k, run.camera_names.index(name), *d.rect, d.score,
                                 LABELS.index(d.label)])  # fmt: skip
        rows = np.array(rows, dtype=float).reshape(-1, 8)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, rows=rows)
    out: dict[int, dict[str, list[CameraDetection]]] = {}
    for k, c, u0, v0, u1, v1, s, lab in rows:
        out.setdefault(int(k), {}).setdefault(run.camera_names[int(c)], []).append(
            CameraDetection(u0, v0, u1, v1, s, LABELS[int(lab)])
        )
    return out


def static_rects(run):
    rects = {}
    for name in run.camera_names:
        imgs = sorted((empty.folder / name).glob("*.png"))
        found = yolox().detect(plt.imread(imgs[len(imgs) // 2])) if imgs else []
        rects[name] = np.array([d.rect for d in found]).reshape(-1, 4)
    return rects


def score(run, fusion, boxes, statics, cameras):
    tracker, m = MultiTargetTracker(MotConfig()), ClearMot()
    labelled = reported = 0
    counts = {"both": 0, "lidar": 0, "camera": 0}
    for k in range(0, len(run), 2):
        frame = run.frame(k)
        lidar = detect_cars(run.lidar_points(frame), det_config, background)
        if fusion is None:
            dets = [(d.x, d.y, None, None) for d in lidar]
        else:
            fused = fuse(lidar, boxes.get(k, {}), cameras, det_config.ground_z, fusion, statics)
            dets = [(d.x, d.y, d.noise, d.label) for d in fused]
            for d in fused:
                counts[d.source] += 1
        xy = np.array([d[:2] for d in dets]).reshape(-1, 2)
        confirmed = tracker.step(frame.t_s, xy, noise=[d[2] for d in dets])
        for trk in confirmed:
            reported += 1
            labelled += trk.last_detection is not None and dets[trk.last_detection][3] is not None
        truth = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= det_config.r_max]
        m.update([b.actor_id for b in truth], [b.corners().mean(axis=0) for b in truth],
                 [t.track_id for t in confirmed], [t.x[:2] for t in confirmed])  # fmt: skip
    frames = len(range(0, len(run), 2))
    return {"mota": m.mota, "idf1": m.idf1, "idsw": m.idsw, "ghosts": m.fp / frames,
            "recall": m.recall, "labelled": labelled / reported if reported else 0.0,
            "counts": counts}  # fmt: skip


results = {name: [] for name in ROWS}
for run in runs:
    print(f"{run.folder.as_posix()}:")
    boxes, statics = camera_boxes(run), static_rects(run)
    cameras = {name: run.camera(name) for name in run.camera_names}
    for name, fusion in ROWS.items():
        r = score(run, fusion, boxes, statics, cameras)
        results[name].append(r)
        c, n = r["counts"], len(range(0, len(run), 2))
        extra = f"  dets/frame both {c['both'] / n:.1f} lidar {c['lidar'] / n:.1f} " \
                f"camera {c['camera'] / n:.1f}" if fusion is not None else ""  # fmt: skip
        print(f"  {name:16s} MOTA {r['mota']:6.1%}  IDF1 {r['idf1']:6.1%}  IDSW {r['idsw']:3d}  "
              f"recall {r['recall']:6.1%}  ghosts/frame {r['ghosts']:.2f}  "
              f"labelled {r['labelled']:5.1%}{extra}")  # fmt: skip

print("\nmean over runs:")
print(f"  {'':16s} {'MOTA':>7s} {'IDF1':>7s} {'IDSW':>6s} {'recall':>7s} {'ghosts':>7s}")
for name, rs in results.items():
    mean = {
        key: np.mean([r[key] for r in rs]) for key in ("mota", "idf1", "idsw", "recall", "ghosts")
    }
    print(f"  {name:16s} {mean['mota']:7.1%} {mean['idf1']:7.1%} {mean['idsw']:6.1f} "
          f"{mean['recall']:7.1%} {mean['ghosts']:7.2f}")  # fmt: skip
if not args.final:
    print("\nrule: highest mean MOTA wins; within 0.5 points of a simpler row -> the simpler row")
