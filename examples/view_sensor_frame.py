"""Look at one tick of a CARLA sensor recording (T11).

Run with the PROJECT venv from the repository root (needs the viz extra):

    python examples/view_sensor_frame.py data/carla/run1
    python examples/view_sensor_frame.py data/carla/run1 200      (tick 200)

Left: bird's-eye view of the lidar points (coloured by height), the radar
detections (red crosses) and the TRUE car footprints (black boxes).
Right: the camera image of the same moment.

This is the check that every coordinate conversion is right: if the black
boxes sit exactly on the clusters of lidar points and the radar crosses land
on the cars, the frames agree. Saves results/sensor_frame.png.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from sentinel_x.carla_sensors import SensorRun

if len(sys.argv) < 2:
    sys.exit("usage: python examples/view_sensor_frame.py data/carla/<run> [tick]")
run = SensorRun(sys.argv[1])
index = int(sys.argv[2]) if len(sys.argv) > 2 else len(run) // 2
every = int(run.meta.get("camera_every", 1))
index -= index % every  # a tick that has a camera image
frame = run.frame(index)

lidar = run.lidar_points(frame)
radar = run.radar_points(frame)
boxes = run.truth(frame.t_s)
above_road = lidar[:, 2] > 0.3  # drop most of the road surface for a clearer view

print(
    f"run: {run.folder.as_posix()}, {len(run)} ticks, showing tick {index} (t = {frame.t_s:.2f} s)"
)
print(f"  lidar: {len(lidar)} points, {above_road.sum()} above 0.3 m")
print(f"  radar: {len(radar)} detections")
print(f"  truth: {len(boxes)} cars")

# share of lidar points above the road that fall inside some true car box
inside = np.zeros(len(lidar), dtype=bool)
for b in boxes:
    poly = b.corners()
    edges = np.roll(poly, -1, axis=0) - poly
    rel = lidar[:, None, :2] - poly[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    inside |= np.all(cross >= 0, axis=1)
hits = inside & above_road
print(f"  {hits.sum()} lidar points above the road lie inside a true car box")

fig, (ax, ax_img) = plt.subplots(1, 2, figsize=(16, 7), width_ratios=[1, 1.2])
pts = lidar[above_road]
sc = ax.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], s=1, cmap="viridis", vmin=0, vmax=3)
ax.scatter(radar[:, 0], radar[:, 1], c="red", marker="x", s=25, label="radar")
for b in boxes:
    ax.add_patch(Polygon(b.corners(), closed=True, fill=False, ec="black", lw=1))
    ax.annotate(str(b.actor_id), (b.x, b.y), fontsize=7)
ax.plot(0, 0, "b^", ms=10, label="pole")
ax.set(xlim=(-60, 60), ylim=(-60, 60), xlabel="x (m)", ylabel="y (m)")
ax.set_title(f"tick {index}: lidar (height colour), radar (x), true cars (boxes)")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.legend(loc="upper right")
fig.colorbar(sc, ax=ax, label="height above road (m)", shrink=0.7)

if frame.camera_path is not None:
    ax_img.imshow(plt.imread(frame.camera_path))
    ax_img.set_title("camera")
ax_img.axis("off")
fig.tight_layout()

out = Path("results") / "sensor_frame.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=110)
print(f"saved {out.as_posix()}")
plt.show()
