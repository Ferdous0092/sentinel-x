"""Demo video of the v0.2 pipeline on one CARLA recording.

Run with the PROJECT venv from the repository root (extras camera, viz and
video, plus models/yolox_s.onnx as in T14b):

    python -m pip install -e ".[camera,viz,video]"
    python examples/demo_video.py data/carla/c4/background data/carla/c4/run1

Writes:

* ``results/demo_<run>.mp4``: one frame per lidar tick (10 Hz), played at
  real speed. Left: bird's-eye view around the pole (lidar points above the
  road, true car boxes in green, radar detections of moving objects as red
  crosses, tracks as coloured dots with ID, camera class and a velocity
  arrow of one second). Right: the four cameras with the YOLOX boxes (cyan)
  and the tracks projected into the image (same colour and ID).
* ``docs/figures/v02_demo.png``: one still for the README (``--still-time``).

The pipeline is exactly the v0.2 one: lidar detector (T13b) -> camera-lidar
fusion for class labels (T14c) -> radar range-rate update at 10 Hz (T15b)
-> multi-target tracker (T13c). Nothing is tuned here; this is a picture of
it, not a score. YOLOX boxes come from the same cache as
``examples/fuse_detections.py`` (results/cache/), so a run that was scored
there does not need YOLOX again.
"""

import argparse
import io
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

from sentinel_x.camera_detection import CameraDetection, YoloxDetector  # noqa: E402
from sentinel_x.carla_sensors import SensorRun, to_rig  # noqa: E402
from sentinel_x.fusion import FusionConfig, fuse  # noqa: E402
from sentinel_x.lidar_detection import (  # noqa: E402
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x.mot import MotConfig, MultiTargetTracker  # noqa: E402
from sentinel_x.radar_detection import RadarDetectorConfig, detect_moving  # noqa: E402
from sentinel_x.radar_tracking import radar_update  # noqa: E402

LABELS = ["car", "motorcycle", "bus", "truck"]
VIEW_M = 60.0

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("empty")
p.add_argument("run")
p.add_argument("--model", default="models/yolox_s.onnx")
p.add_argument("--out", default=None, help="video file (default results/demo_<run>.mp4)")
p.add_argument("--still", default="docs/figures/v02_demo.png")
p.add_argument("--still-time", type=float, default=15.0, help="seconds into the run")
p.add_argument("--seconds", type=float, default=None, help="only the first N seconds")
args = p.parse_args()

empty, run = SensorRun(args.empty), SensorRun(args.run)
out = Path(args.out or f"results/demo_{run.folder.name}.mp4")
model = Path(args.model)

empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
det_config = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(empty_frames))
background = LidarBackground.build(iter(empty_frames), det_config)
radar_config = replace(RadarDetectorConfig(), ground_z=det_config.ground_z, r_max=det_config.r_max)
cameras = {name: run.camera(name) for name in run.camera_names}
detector = None


def yolox():
    global detector
    if detector is None:
        if not model.is_file():
            sys.exit(f"{model} not found: download YOLOX-S as in T14b")
        detector = YoloxDetector(str(model))
    return detector


def camera_boxes():
    """{tick: {camera: [CameraDetection]}}, same cache file as fuse_detections.py."""
    cache = Path("results") / "cache" / (run.folder.as_posix().replace("/", "_") + "_yolox.npz")
    if cache.is_file():
        rows = np.load(cache)["rows"]
    else:
        print(f"running YOLOX on {run.folder.as_posix()} (cached afterwards) ...")
        rows = []
        for k in range(0, len(run), 2):
            for name, path in run.frame(k).camera_paths.items():
                for d in yolox().detect(plt.imread(path)):
                    rows.append([k, run.camera_names.index(name), *d.rect, d.score,
                                 LABELS.index(d.label)])  # fmt: skip
        rows = np.array(rows, dtype=float).reshape(-1, 8)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, rows=rows)
    boxes: dict[int, dict[str, list[CameraDetection]]] = {}
    for k, c, u0, v0, u1, v1, s, lab in rows:
        boxes.setdefault(int(k), {}).setdefault(run.camera_names[int(c)], []).append(
            CameraDetection(u0, v0, u1, v1, s, LABELS[int(lab)])
        )
    return boxes


def static_rects():
    """Parked cars (map meshes) seen by YOLOX on the empty street, as in T14c."""
    if not model.is_file():
        print(f"note: {model} not found, parked cars are not masked for the labels")
        return None
    rects = {}
    for name in run.camera_names:
        imgs = sorted((empty.folder / name).glob("*.png"))
        found = yolox().detect(plt.imread(imgs[len(imgs) // 2])) if imgs else []
        rects[name] = np.array([d.rect for d in found]).reshape(-1, 4)
    return rects


def radar_pose():
    origin, ahead = to_rig(np.array([[0.0, 0, 0], [1.0, 0, 0]]), run.sensor_to_world("radar"),
                           run.rig_location)  # fmt: skip
    fwd = (ahead - origin)[:2]
    return origin[:2], fwd / np.linalg.norm(fwd)


boxes, statics = camera_boxes(), static_rects()
radar_xy, radar_fwd = radar_pose()
half_fov = np.radians(float(run.meta["sensors"]["radar"].get("attributes", {})
                            .get("horizontal_fov", 60.0)) / 2)  # fmt: skip
tracker = MultiTargetTracker(MotConfig())
labels: dict[int, str] = {}
colours = plt.get_cmap("tab20").colors

ticks = range(0, len(run) - len(run) % 2, 2)
if args.seconds is not None:
    ticks = [k for k in ticks if run.frame(k).t_s - run.frame(0).t_s <= args.seconds]
t0 = run.frame(0).t_s
still_tick = min(ticks, key=lambda k: abs(run.frame(k).t_s - t0 - args.still_time))

fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
grid = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], left=0.05, right=0.99, top=0.93,
                        bottom=0.04, wspace=0.06, hspace=0.12)  # fmt: skip
bev = fig.add_subplot(grid[:, 0])
cam_axes = {}
for n, name in enumerate(run.camera_names[:4]):
    ax = fig.add_subplot(grid[n // 2, 1 + n % 2])
    ax.set_axis_off()
    cam_axes[name] = ax


def draw(k):
    frame = run.frame(k)
    radar_dets = detect_moving(run.radar_points(frame), frame.radar[:, 3], radar_config)
    radar_update(tracker, frame.t_s, radar_dets, radar_xy)
    lidar_points = run.lidar_points(frame)
    lidar = detect_cars(lidar_points, det_config, background)
    fused = fuse(lidar, boxes.get(k, {}), cameras, det_config.ground_z, FusionConfig(), statics)
    xy = np.array([(d.x, d.y) for d in fused]).reshape(-1, 2)
    confirmed = tracker.step(frame.t_s, xy, noise=[d.noise for d in fused])
    for trk in tracker.tracks:
        if trk.last_detection is not None and fused[trk.last_detection].label is not None:
            labels[trk.track_id] = fused[trk.last_detection].label
    truth = [b for b in run.truth(frame.t_s) if np.hypot(b.x, b.y) <= VIEW_M]

    # --- bird's-eye view -------------------------------------------------------
    bev.cla()
    near = np.hypot(lidar_points[:, 0], lidar_points[:, 1]) <= VIEW_M
    above = lidar_points[(lidar_points[:, 2] > det_config.ground_z + 0.3) & near]
    if len(above) > 8000:
        above = above[:: len(above) // 8000 + 1]
    bev.scatter(above[:, 0], above[:, 1], s=0.3, c="0.6", linewidths=0)
    for b in truth:
        bev.add_patch(Polygon(b.corners(), closed=True, fill=False, ec="tab:green", lw=1.0))
    for side in (-half_fov, half_fov):
        c, s = np.cos(side), np.sin(side)
        end = radar_xy + VIEW_M * np.array([c * radar_fwd[0] - s * radar_fwd[1],
                                            s * radar_fwd[0] + c * radar_fwd[1]])  # fmt: skip
        bev.plot([radar_xy[0], end[0]], [radar_xy[1], end[1]], color="tab:red", lw=0.6, ls=":")
    if radar_dets:
        r = np.array([(d.x, d.y) for d in radar_dets])
        bev.scatter(r[:, 0], r[:, 1], marker="x", s=40, c="tab:red", linewidths=1.5)
    for trk in confirmed:
        col = colours[trk.track_id % len(colours)]
        x, y, vx, vy = trk.x
        bev.scatter([x], [y], s=40, color=col, edgecolors="black", linewidths=0.6, zorder=5)
        bev.arrow(x, y, vx, vy, color=col, width=0.25, length_includes_head=True, zorder=4)
        name = labels.get(trk.track_id, "")
        bev.text(x + 1.2, y + 1.2, f"{trk.track_id} {name}", fontsize=7, color="black",
                 zorder=6)  # fmt: skip
    bev.scatter([0], [0], marker="^", s=80, c="black", zorder=6)
    bev.set_xlim(-VIEW_M, VIEW_M)
    bev.set_ylim(-VIEW_M, VIEW_M)
    bev.set_aspect("equal")
    bev.set_xlabel("x (m, pole frame)")
    bev.set_ylabel("y (m)")
    bev.set_title("grey: lidar   green: true cars   red x: radar (moving)   dots: tracks",
                  fontsize=9)  # fmt: skip

    # --- cameras ---------------------------------------------------------------
    for name, ax in cam_axes.items():
        for artist in list(ax.patches) + list(ax.texts) + list(ax.images) + list(ax.collections):
            artist.remove()
        path = frame.camera_paths.get(name)
        cam = cameras[name]
        if path is not None:
            ax.imshow(plt.imread(path)[::2, ::2], extent=(0, cam.width, cam.height, 0))
        ax.set_xlim(0, cam.width)
        ax.set_ylim(cam.height, 0)
        for d in boxes.get(k, {}).get(name, []):
            ax.add_patch(Rectangle((d.u0, d.v0), d.u1 - d.u0, d.v1 - d.v0, fill=False,
                                   ec="cyan", lw=1.0))  # fmt: skip
        if confirmed:
            pts = np.array([[t.x[0], t.x[1], det_config.ground_z + 0.8] for t in confirmed])
            uv, depth = cam.project(pts)
            for trk, (u, v), dep in zip(confirmed, uv, depth, strict=True):
                if dep > 1.0 and 0 <= u < cam.width and 0 <= v < cam.height:
                    col = colours[trk.track_id % len(colours)]
                    ax.scatter([u], [v], s=30, color=col, edgecolors="black", linewidths=0.6)
                    ax.text(u + 6, v - 6, str(trk.track_id), fontsize=7, color="white",
                            bbox={"fc": col, "ec": "none", "pad": 0.8})  # fmt: skip
        ax.set_title(name, fontsize=9)
    fig.suptitle(
        f"SENTINEL-X v0.2   CARLA {run.meta.get('map', '?').split('/')[-1]}   "
        f"t = {frame.t_s - t0:5.1f} s   lidar + 4 cameras (YOLOX) + Doppler radar -> tracker   "
        f"tracks {len(confirmed)}, cars within {VIEW_M:.0f} m {len(truth)}",
        fontsize=11,
    )


try:
    import imageio_ffmpeg

    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    print("note: imageio-ffmpeg not installed (extra 'video'); trying a system ffmpeg")
out.parent.mkdir(parents=True, exist_ok=True)
writer = animation.FFMpegWriter(fps=10, codec="libx264", bitrate=4000,
                                extra_args=["-pix_fmt", "yuv420p"])  # fmt: skip
with writer.saving(fig, str(out), dpi=100):
    for n, k in enumerate(ticks):
        draw(k)
        writer.grab_frame()
        if k == still_tick:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=75)
            from PIL import Image

            still = Path(args.still)
            still.parent.mkdir(parents=True, exist_ok=True)
            Image.open(buf).convert("RGB").quantize(colors=256).save(still)
            print(f"  still at t = {run.frame(k).t_s - t0:.1f} s -> {still.as_posix()} "
                  f"({still.stat().st_size / 1e6:.2f} MB)")  # fmt: skip
        if n % 50 == 0:
            print(f"  frame {n + 1}/{len(ticks)}")
print(f"wrote {out.as_posix()} ({len(ticks)} frames, {len(ticks) / 10:.0f} s)")
