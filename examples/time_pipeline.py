"""Where does the time go? Per-stage timing of the v0.2 pipeline (v0.3 speed work).

Run with the PROJECT venv from the repository root (camera + viz extras,
models/yolox_s.onnx):

    python examples/time_pipeline.py data/carla/c4/background data/carla/c4/run1

Optional: --frames 100 (lidar frames to time, after 5 warm-up frames),
--provider cpu | cuda | tensorrt (ONNX Runtime backend for YOLOX),
--opencv (read the PNGs and resize the images with OpenCV instead of
matplotlib/numpy; needs the "camera-fast" extra).

Per lidar frame (10 Hz, so the budget for real time is 100 ms) it times:

    load        read the frame file + 4 camera PNGs from disk
    lidar       background removal + clustering (T13b)
    radar       Doppler filter + clustering (T15a)
    yolox pre   letterbox of the 4 images (resize, pad, to a tensor)
    yolox run   the neural network itself, 4 images (ONNX Runtime)
    yolox post  decoding + NMS of the 4 outputs
    fusion      camera-lidar matching (T14c)
    tracker     radar range-rate update + multi-target tracker (T15b, T13c)

and prints mean, median and 95th percentile in milliseconds. Nothing is
cached: YOLOX really runs on every image.

Two totals are printed. "load" is a REPLAY cost (decoding PNG files from
disk); in a car the images arrive from the camera driver already decoded,
so "processing" (everything except load) is the number to compare with the
100 ms budget. Both are reported, never only the nicer one.
"""

import argparse
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.camera_detection import PROVIDERS, YoloxDetector, letterbox, postprocess
from sentinel_x.carla_sensors import SensorRun, to_rig
from sentinel_x.fusion import FusionConfig, fuse
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import MotConfig, MultiTargetTracker
from sentinel_x.radar_detection import RadarDetectorConfig, detect_moving
from sentinel_x.radar_tracking import radar_update

STAGES = ["load", "lidar", "radar", "yolox pre", "yolox run", "yolox post", "fusion", "tracker"]
WARMUP = 5

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("empty")
p.add_argument("run")
p.add_argument("--model", default="models/yolox_s.onnx")
p.add_argument("--frames", type=int, default=100)
p.add_argument("--provider", choices=sorted(PROVIDERS), default="cpu")
p.add_argument("--opencv", action="store_true", help="OpenCV for PNG reading and resizing")
args = p.parse_args()

if args.opencv:
    import cv2

    def read_image(path):
        return cv2.imread(str(path), cv2.IMREAD_COLOR)  # uint8, BGR (what YOLOX wants)
else:
    read_image = plt.imread  # float 0-1, RGB
resize = "opencv" if args.opencv else "numpy"

empty, run = SensorRun(args.empty), SensorRun(args.run)
empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
det_config = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
background = LidarBackground.build(iter(empty_frames), det_config)
radar_config = replace(RadarDetectorConfig(), ground_z=det_config.ground_z, r_max=det_config.r_max)
cameras = {name: run.camera(name) for name in run.camera_names}
yolox = YoloxDetector(args.model, providers=PROVIDERS[args.provider], resize=resize)
origin, _ = to_rig(np.array([[0.0, 0, 0], [1.0, 0, 0]]), run.sensor_to_world("radar"),
                   run.rig_location)  # fmt: skip
radar_xy = origin[:2]
tracker = MultiTargetTracker(MotConfig())

ticks = list(range(0, len(run), 2))[: args.frames + WARMUP]
times = {s: [] for s in STAGES}
for n, k in enumerate(ticks):
    t = {}
    c0 = time.perf_counter()
    frame = run.frame(k)
    points = run.lidar_points(frame)
    images = {name: read_image(path) for name, path in frame.camera_paths.items()}
    c1 = time.perf_counter()
    lidar = detect_cars(points, det_config, background)
    c2 = time.perf_counter()
    radar = detect_moving(run.radar_points(frame), frame.radar[:, 3], radar_config)
    c3 = time.perf_counter()
    pre = run_t = post = 0.0
    boxes = {}
    for name, img in images.items():
        a = time.perf_counter()
        img = np.asarray(img)[:, :, :3]
        if img.dtype != np.uint8 and img.max() <= 1.0:
            img = img * 255.0
        tensor, ratio = letterbox(img, yolox.size, resize, bgr=args.opencv)
        b = time.perf_counter()
        raw = yolox.session.run(None, {yolox.input_name: tensor})[0][0]
        c = time.perf_counter()
        boxes[name] = postprocess(raw, ratio, img.shape[:2], yolox.score_threshold,
                                  yolox.nms_iou, size=yolox.size)  # fmt: skip
        d = time.perf_counter()
        pre, run_t, post = pre + (b - a), run_t + (c - b), post + (d - c)
    c4 = time.perf_counter()
    fused = fuse(lidar, boxes, cameras, det_config.ground_z, FusionConfig())
    c5 = time.perf_counter()
    radar_update(tracker, frame.t_s, radar, radar_xy)
    xy = np.array([(f.x, f.y) for f in fused]).reshape(-1, 2)
    tracker.step(frame.t_s, xy, noise=[f.noise for f in fused])
    c6 = time.perf_counter()
    if n < WARMUP:
        continue
    for stage, seconds in zip(STAGES, [c1 - c0, c2 - c1, c3 - c2, pre, run_t, post, c5 - c4,
                                       c6 - c5], strict=True):  # fmt: skip
        times[stage].append(seconds * 1000)

total = np.sum([times[s] for s in STAGES], axis=0)
processing = total - np.array(times["load"])
print(f"{run.folder.as_posix()}: {len(total)} lidar frames, 4 cameras, "
      f"YOLOX on {yolox.providers[0]} (asked: {args.provider}), resize: {resize}")  # fmt: skip
print(f"  {'stage':12s} {'mean':>8s} {'median':>8s} {'p95':>8s} {'share':>7s}   (ms per frame)")
for s in STAGES:
    v = np.array(times[s])
    print(f"  {s:12s} {v.mean():8.2f} {np.median(v):8.2f} {np.percentile(v, 95):8.2f} "
          f"{v.mean() / total.mean():7.1%}")  # fmt: skip
for name, v in [("TOTAL", total), ("processing", processing)]:
    print(f"  {name:12s} {v.mean():8.2f} {np.median(v):8.2f} {np.percentile(v, 95):8.2f}")
budget = 100.0
print(f"\nreal-time budget at 10 Hz: {budget:.0f} ms per frame (checked on the p95)")
for name, v in [("with disk loading", total), ("processing only", processing)]:
    verdict = "OK" if np.percentile(v, 95) <= budget else "NOT real-time"
    print(f"  {name:18s} -> {verdict} (about {1000 / v.mean():.1f} frames per second)")
