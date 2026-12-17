"""Radar speed as an extra update for the lidar tracks.

T15a showed what the roadside radar is good at: its range rate (speed along
the line of sight) is accurate to about 0.34 m/s, but its position is off by
1-1.5 m and it finds only about one moving car in five. So the radar does
NOT start tracks here. It only adds one number to tracks that already exist:

    range rate  h(x) = (d . v) / |d|,   d = track position - radar position

where v = (vx, vy) is the track's velocity. This is non-linear in the state,
so the EKF needs its Jacobian (how h changes when each state entry changes):

    dh/d(position) = (v - h d / |d|) / |d|
    dh/d(velocity) = d / |d|            (the line-of-sight unit vector)

Steps for every radar frame:

1. Predict the tracks to the radar time (if they are not there yet).
2. Pair radar detections with tracks. Both the position (bias-corrected,
   with the large radar position noise) and the range rate must fit: a
   3-D Mahalanobis gate (chi-square, 3 degrees of freedom, 99 %: 11.34) and
   the Hungarian method on d^2.
3. Update each paired track with the RANGE RATE ONLY. The radar position is
   used for pairing, never to move the track (the lidar is 3-5 x better).

Sign convention (checked on the CARLA data in T15a): v = +d(range)/dt, so a
car moving away has a positive radar velocity. ``sign`` lets another radar
use the opposite convention.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sentinel_x.association import hungarian
from sentinel_x.ekf import predict, update
from sentinel_x.mot import MultiTargetTracker
from sentinel_x.radar_detection import RadarDetection


@dataclass(frozen=True)
class RadarUpdateConfig:
    range_rate_std: float = 0.35  # m/s, measured 0.34
    along_std: float = 1.2  # m, measured 1.10 along the line of sight
    across_std: float = 1.5  # m, measured 1.42 across
    along_bias: float = 1.3  # m, detections sit this much too close to the radar (measured 1.27)
    gate: float = 11.34  # chi-square, 3 dof, 99 %
    sign: float = 1.0  # CARLA: v = +d(range)/dt


def range_rate(x: np.ndarray, sensor_xy: np.ndarray) -> tuple[float, np.ndarray]:
    """Expected range rate of state x = [px, py, vx, vy] and its 1 x 4 Jacobian."""
    d = x[:2] - sensor_xy
    r = max(float(np.linalg.norm(d)), 1e-6)
    u = d / r
    h = float(u @ x[2:])
    J = np.concatenate([(x[2:] - h * u) / r, u])[None, :]
    return h, J


def radar_update(
    tracker: MultiTargetTracker,
    t: float,
    detections: list[RadarDetection],
    sensor_xy: np.ndarray,
    config: RadarUpdateConfig | None = None,
) -> list[tuple[int, int]]:
    """Use one radar frame on the tracker's tracks; returns (track index, detection index) pairs."""
    c = config or RadarUpdateConfig()
    sensor_xy = np.asarray(sensor_xy, dtype=float)
    for trk in tracker.tracks:
        if trk.t != t:
            trk.x, trk.P = predict(trk.x, trk.P, t - trk.t, tracker.config.q)
            trk.t = t
    if not detections or not tracker.tracks:
        return []

    meas = []
    for d in detections:
        rel = np.array([d.x, d.y]) - sensor_xy
        u = rel / max(float(np.linalg.norm(rel)), 1e-6)
        rot = np.array([[u[0], -u[1]], [u[1], u[0]]])
        R = np.zeros((3, 3))
        R[:2, :2] = rot @ np.diag([c.along_std**2, c.across_std**2]) @ rot.T
        R[2, 2] = c.range_rate_std**2
        z = np.array([d.x + c.along_bias * u[0], d.y + c.along_bias * u[1], c.sign * d.v])
        meas.append((z, R))

    cost = np.full((len(tracker.tracks), len(detections)), np.inf)
    for i, trk in enumerate(tracker.tracks):
        h, J = range_rate(trk.x, sensor_xy)
        H3 = np.vstack([np.eye(2, 4), J])
        expected = np.array([trk.x[0], trk.x[1], h])
        for j, (z, R) in enumerate(meas):
            y = z - expected
            S = H3 @ trk.P @ H3.T + R
            d2 = float(y @ np.linalg.solve(S, y))
            if d2 <= c.gate:
                cost[i, j] = d2
    pairs = list(hungarian(cost))
    for i, j in pairs:
        trk = tracker.tracks[i]
        h, J = range_rate(trk.x, sensor_xy)
        z = meas[j][0][2:]
        R1 = np.array([[c.range_rate_std**2]])
        trk.x, trk.P, _ = update(trk.x, trk.P, z, np.array([h]), J, R1)
    return pairs
