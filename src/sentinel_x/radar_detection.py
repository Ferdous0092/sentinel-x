"""Find moving cars in the roadside radar data (T15).

The radar (CARLA ``sensor.other.radar``, 60 x 10 degrees, on the pole) sends
about 300 rays per tick. Each return has a range, two angles and a **radial
velocity** (Doppler): how fast the reflecting surface moves along the line
of sight. Almost all returns come from the road and buildings (T12: ~280 per
frame even with no cars at all), which is why radar data looks like noise.

The pole does not move, so everything static has a Doppler speed of exactly
zero. That gives a very simple and strong filter:

1. keep returns with ``|v| >= v_min`` (moving things only),
2. keep returns within ``r_max`` and above the road (``z_min`` over ground),
3. group the rest: two returns belong to the same object if they are within
   ``eps`` metres of each other AND their speeds differ by at most ``dv``
   (single-linkage clustering, like DBSCAN with min_samples = 1),
4. one detection per group: mean position, median speed, number of returns.

What this cannot see: cars that stand still (zero Doppler, like the road)
and cars too close below the beam (pitch -5 deg, 10 deg tall beam).

The sign of CARLA's velocity is checked against the truth in
``examples/radar_detections.py`` instead of being assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadarDetectorConfig:
    v_min: float = 0.5  # m/s; static world has exactly 0
    r_max: float = 60.0  # same range as the lidar evaluation
    z_min: float = 0.2  # above the road (rig frame z - ground_z)
    eps: float = 2.5  # m, neighbours in the same group
    dv: float = 1.5  # m/s, max speed difference inside a group
    ground_z: float = 0.0


@dataclass(frozen=True)
class RadarDetection:
    x: float
    y: float
    v: float  # radial velocity as CARLA reports it (median of the group)
    n_returns: int


def cluster(xy: np.ndarray, v: np.ndarray, eps: float, dv: float) -> np.ndarray:
    """Group label per point: same group if a chain of neighbours connects them."""
    n = len(xy)
    labels = -np.ones(n, dtype=int)
    if n == 0:
        return labels
    close = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2) <= eps
    close &= np.abs(v[:, None] - v[None, :]) <= dv
    group = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        stack = [start]
        labels[start] = group
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(close[i] & (labels < 0)):
                labels[j] = group
                stack.append(j)
        group += 1
    return labels


def detect_moving(
    points_rig: np.ndarray, velocity: np.ndarray, config: RadarDetectorConfig | None = None
) -> list[RadarDetection]:
    """Radar returns in the rig frame (M, 3) + their radial speeds (M,) -> moving objects."""
    c = config or RadarDetectorConfig()
    pts = np.asarray(points_rig, dtype=float).reshape(-1, 3)
    v = np.asarray(velocity, dtype=float).reshape(-1)
    keep = (np.abs(v) >= c.v_min) & (np.hypot(pts[:, 0], pts[:, 1]) <= c.r_max)
    keep &= pts[:, 2] - c.ground_z >= c.z_min
    pts, v = pts[keep], v[keep]
    labels = cluster(pts[:, :2], v, c.eps, c.dv)
    out = []
    for g in range(labels.max() + 1 if len(labels) else 0):
        m = labels == g
        x, y = pts[m, :2].mean(axis=0)
        out.append(RadarDetection(float(x), float(y), float(np.median(v[m])), int(m.sum())))
    return out
