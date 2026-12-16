"""Check the camera geometry: draw true car boxes and lidar points on a CARLA image (T14a).

Run with the PROJECT venv from the repository root (needs the viz extra):

    python examples/view_camera_projection.py data/carla/run1 data/carla/background 300

Arguments: a recording, the empty-street recording (to find the road
height, as in T13b) and optionally the tick to draw (default 300).

Before a camera detector can be scored or matched with the lidar, the
projection rig frame -> pixels must be right. Two checks:

1. Picture: the yellow rectangles (true 3-D car boxes projected into the
   image) must sit on the cars, and the lidar points must lie on the cars
   and the road where you see them.
2. Number: compare each image with an image of the EMPTY street from the
   same camera. Pixels that changed are cars (and their shadows). For cars
   the lidar clearly sees, the share of changed pixels inside the projected
   box must be high and much higher than in a same-size box right beside
   it. If both are similar, the camera matrix, the axes or the sign of v is
   wrong, and no detector can fix that. (Checking lidar points against the
   box would prove nothing: a point inside a 3-D box ALWAYS projects inside
   its rectangle, even with a wrong camera.)

Cars hidden behind other cars or buildings still get a rectangle: the
truth does not know about occlusion. Only the lidar points tell you which
cars are actually visible.

Saves results/camera_projection.png.
"""

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import LidarDetectorConfig, estimate_ground_z

if len(sys.argv) < 3:
    sys.exit("usage: python examples/view_camera_projection.py <run> <empty run> [tick]")
run, empty = SensorRun(sys.argv[1]), SensorRun(sys.argv[2])
tick = int(sys.argv[3]) if len(sys.argv) > 3 else 300
empty_frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
ground_z = estimate_ground_z(empty_frames)
det_config = replace(LidarDetectorConfig(), ground_z=ground_z)
cam = run.camera()


def inside_footprint(points_xy, box):
    poly = box.corners()
    edges = np.roll(poly, -1, axis=0) - poly
    rel = points_xy[:, None, :] - poly[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return np.all(cross >= 0, axis=1)


# --- 2. the number, over many frames -----------------------------------------
# The empty-street recording was made from the same pole with the same
# camera, so pixels that differ from it are (mostly) cars and their shadows.
# If the projection is right, a visible car's box is full of changed pixels;
# the same-sized box shifted sideways next to it has far fewer.
empty_images = sorted((empty.folder / "camera").glob("*.png"))
if not empty_images:
    sys.exit(f"{empty.folder}: no camera images")
background_img = plt.imread(empty_images[len(empty_images) // 2])[:, :, :3]


def changed_share(changed, rect):
    u0, v0, u1, v1 = (int(round(x)) for x in rect)
    patch = changed[max(v0, 0) : v1 + 1, max(u0, 0) : u1 + 1]
    return float(patch.mean()) if patch.size else float("nan")


on_box, beside_box = [], []
frames_checked = 0
for k in range(0, len(run), 20):  # every 10th camera frame (camera = every 2nd tick)
    frame = run.frame(k)
    if frame.camera_path is None:
        continue
    frames_checked += 1
    changed = np.abs(plt.imread(frame.camera_path)[:, :, :3] - background_img).max(axis=2) > 0.1
    pts = run.lidar_points(frame)
    z = pts[:, 2]
    for box in run.truth(frame.t_s):
        rect = cam.box_rect(box, ground_z)
        if rect is None:
            continue
        on_car = inside_footprint(pts[:, :2], box) & (z > ground_z + 0.3)
        if on_car.sum() < 20:  # probably hidden; the truth does not know about occlusion
            continue
        u0, v0, u1, v1 = rect
        w = u1 - u0
        if w < 8 or (v1 - v0) < 8:  # too small to say anything
            continue
        on_box.append(changed_share(changed, rect))
        side = (u1 + 0.5 * w, v0, u1 + 1.5 * w, v1) if u1 + 1.5 * w < cam.width else (
            u0 - 1.5 * w, v0, u0 - 0.5 * w, v1)  # fmt: skip
        beside_box.append(changed_share(changed, side))

print(f"run: {run.folder.as_posix()}, road height {ground_z:+.2f} m (rig frame)")
print(f"camera: {cam.width}x{cam.height} px, focal length {cam.K[0, 0]:.1f} px")
print(f"checked {frames_checked} camera frames, {len(on_box)} visible cars (>= 20 lidar points)")
print("pixels that differ from the empty street (median over cars):")
print(f"  inside the projected box:      {np.nanmedian(on_box):6.1%}")
print(f"  same-size box right beside it: {np.nanmedian(beside_box):6.1%}")
print("  (projection is right if 'inside' is high and much larger than 'beside')")

# --- 1. the picture -----------------------------------------------------------
frame = run.frame(tick)
if frame.camera_path is None:
    sys.exit(f"tick {tick} has no camera image (images are saved every 2nd tick): try {tick + 1}")
img = plt.imread(frame.camera_path)
pts = run.lidar_points(frame)
uv, depth = cam.project(pts)
keep = (depth > 1.0) & (np.hypot(pts[:, 0], pts[:, 1]) <= det_config.r_max)
keep &= (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)

fig, ax = plt.subplots(figsize=(12, 7))
ax.imshow(img)
sc = ax.scatter(uv[keep, 0], uv[keep, 1], c=depth[keep], s=1.5, cmap="turbo", vmin=0, vmax=60)
fig.colorbar(sc, ax=ax, fraction=0.03, label="lidar point distance from camera (m)")
drawn = 0
for box in run.truth(frame.t_s):
    rect = cam.box_rect(box, ground_z)
    if rect is None:
        continue
    drawn += 1
    u0, v0, u1, v1 = rect
    ax.add_patch(plt.Rectangle((u0, v0), u1 - u0, v1 - v0, fill=False, ec="yellow", lw=1.5))
    ax.text(u0, v0 - 3, str(box.actor_id), color="yellow", fontsize=7)
ax.set(xlim=(0, cam.width), ylim=(cam.height, 0))
ax.set_title(f"tick {tick}: true boxes (yellow, {drawn} in view) and lidar points")
ax.axis("off")
fig.tight_layout()
out = Path("results") / "camera_projection.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=110)
print(f"tick {tick}: {drawn} true car boxes in the image, {int(keep.sum())} lidar points drawn")
print(f"saved {out.as_posix()}")
plt.show()
