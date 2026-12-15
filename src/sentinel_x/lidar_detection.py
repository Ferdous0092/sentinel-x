"""Turn a lidar point cloud into car detections (T12).

A classic, explainable pipeline with no learning, numpy only:

1. **Height filter.** Keep points between ``z_min`` and ``z_max`` above the
   road. That removes the road surface and most of the tops of buildings
   and trees. "Above the road" means above ``ground_z``, the road height in
   the rig frame; :func:`estimate_ground_z` measures it from an empty-street
   recording (on Town10 the rig origin is 0.6 m above the road).
2. **Range filter.** Keep points between ``r_min`` and ``r_max`` metres.
3. **Grid clustering.** Drop the points into a bird's-eye grid of ``cell``
   metre squares. Occupied squares that touch (also diagonally) form one
   object. This is the grid version of DBSCAN: fast, deterministic, and
   easy to explain.
   Optionally, points on the static BACKGROUND are removed first (see
   :class:`LidarBackground`): the pole never moves, so walls, poles and
   parked scenery always occupy the same grid squares.
4. **Box fit.** For each object, find its main direction (PCA of its x/y
   points), measure its length and width along that direction, and keep it
   only if it has the size of a car. Walls are too long, poles and tree
   trunks too small.

The reported position is the centre of the fitted box. A lidar sees only
the near side of a car, so this centre is biased towards the sensor by up
to half a car width; ``examples/lidar_detections.py`` measures that bias
and the noise on real CARLA data, so the tracker's R comes from data
instead of a guess.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LidarDetectorConfig:
    z_min: float = 0.3
    z_max: float = 2.5
    r_min: float = 2.0
    r_max: float = 60.0
    cell: float = 0.75  # T13b: 0.5 split cars into pieces (chosen on dev runs 1, 4, 5)
    min_points: int = 3  # T13b (was 5); helps only together with the ground fix
    min_length: float = 1.0
    max_length: float = 14.0  # T13b: buses and trucks are up to ~12 m (was 7.5)
    max_width: float = 3.2
    min_height: float = 0.8  # tallest point of the object above the road
    ground_z: float = 0.0  # road height in the rig frame; all heights are measured from it
    # grid square size of the background mask; None = same as ``cell``. A fine
    # mask removes less of a car parked next to a wall.
    background_cell: float | None = None


@dataclass(frozen=True)
class LidarDetection:
    x: float
    y: float
    length: float
    width: float
    yaw_deg: float  # direction of the long side, modulo 180
    n_points: int
    z_top: float


_SPAN = 1 << 21  # cell indices fit easily: 2^21 cells of 0.5 m is 1000 km


def cell_keys(xy: np.ndarray, cell: float) -> np.ndarray:
    """One int64 key per point for the grid square it falls in."""
    ij = np.floor(np.asarray(xy, dtype=float).reshape(-1, 2) / cell).astype(np.int64)
    return (ij[:, 0] + _SPAN) * (2 * _SPAN) + (ij[:, 1] + _SPAN)


def _neighbour_offsets(full: bool) -> list[int]:
    half = [(1, -1), (1, 0), (1, 1), (0, 1)]
    pairs = half + [(-di, -dj) for di, dj in half] if full else half
    return [di * (2 * _SPAN) + dj for di, dj in pairs]


class LidarBackground:
    """Grid squares that are occupied even when the street is empty.

    Built from a recording WITHOUT cars (``carla_record_sensors.py
    --vehicles 0``): every square that holds points in at least
    ``min_share`` of the frames is static background. Each such square is
    widened by one square in every direction, because the lidar samples a
    wall at slightly different spots from frame to frame.

    Limit: anything that was not there during the empty recording (a
    parked car, a construction site) is still foreground.
    """

    def __init__(self, keys: np.ndarray, cell: float) -> None:
        self.keys = np.unique(np.asarray(keys, dtype=np.int64))
        self.cell = cell

    @classmethod
    def build(
        cls,
        frames,
        config: LidarDetectorConfig | None = None,
        min_share: float = 0.3,
    ) -> LidarBackground:
        """``frames``: iterable of (N, 3) rig-frame point clouds of the empty street."""
        c = config or LidarDetectorConfig()
        cell = c.background_cell or c.cell
        counts: dict[int, int] = {}
        n = 0
        for pts in frames:
            n += 1
            for key in np.unique(cell_keys(_band(pts, c)[:, :2], cell)):
                counts[int(key)] = counts.get(int(key), 0) + 1
        if n == 0:
            raise ValueError("no frames to build a background from")
        static = np.array([k for k, v in counts.items() if v >= min_share * n], dtype=np.int64)
        grown = [static] + [static + off for off in _neighbour_offsets(full=True)]
        return cls(np.concatenate(grown), cell)

    def __len__(self) -> int:
        return len(self.keys)

    def contains(self, points: np.ndarray) -> np.ndarray:
        """True for every point that falls on a background square."""
        if len(self.keys) == 0:
            return np.zeros(len(points), dtype=bool)
        keys = cell_keys(np.asarray(points)[:, :2], self.cell)
        pos = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        return self.keys[pos] == keys


def estimate_ground_z(frames, r_min: float = 6.0, r_max: float = 20.0) -> float:
    """Road height in the rig frame, from point clouds of the EMPTY street.

    Per frame: the 5th percentile of z of the points between ``r_min`` and
    ``r_max`` metres (mostly road, so the low end of z is the road itself);
    then the median over frames. Too close, the lidar sees nothing (blind
    zone under the pole); too far, the road is hit at a grazing angle.
    """
    lows = []
    for pts in frames:
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        r = np.hypot(pts[:, 0], pts[:, 1])
        z = pts[(r >= r_min) & (r <= r_max), 2]
        if len(z):
            lows.append(np.percentile(z, 5))
    if not lows:
        raise ValueError("no points between r_min and r_max: cannot find the road")
    return float(np.median(lows))


def _band(points: np.ndarray, c: LidarDetectorConfig) -> np.ndarray:
    """Points inside the height and range limits."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    r = np.hypot(pts[:, 0], pts[:, 1])
    z = pts[:, 2] - c.ground_z
    keep = (z >= c.z_min) & (z <= c.z_max) & (r >= c.r_min) & (r <= c.r_max)
    return pts[keep]


def grid_clusters(xy: np.ndarray, cell: float) -> np.ndarray:
    """Cluster label per point: points in touching grid cells share a label.

    Labels are 0..k-1. Vectorised union of neighbouring occupied cells
    (label propagation), so it stays fast for tens of thousands of points.
    """
    if len(xy) == 0:
        return np.zeros(0, dtype=int)
    cells, point_cell = np.unique(cell_keys(xy, cell), return_inverse=True)
    n = len(cells)
    edges_a, edges_b = [], []
    for offset in _neighbour_offsets(full=False):  # half of the 8 neighbours is enough
        nb = cells + offset
        pos = np.searchsorted(cells, nb)
        pos = np.minimum(pos, n - 1)
        hit = cells[pos] == nb
        edges_a.append(np.nonzero(hit)[0])
        edges_b.append(pos[hit])
    a, b = np.concatenate(edges_a), np.concatenate(edges_b)
    labels = np.arange(n)
    while True:  # each pass spreads the smallest label one step further
        low = np.minimum(labels[a], labels[b])
        new = labels.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]  # shortcut chains
        if np.array_equal(new, labels):
            break
        labels = new
    _, compact = np.unique(labels, return_inverse=True)
    return compact[point_cell]


def fit_box(xy: np.ndarray) -> tuple[float, float, float, float, float]:
    """(cx, cy, length, width, yaw_deg) of the PCA-aligned box around ``xy``."""
    mean = xy.mean(axis=0)
    if len(xy) < 2:
        return float(mean[0]), float(mean[1]), 0.0, 0.0, 0.0
    cov = np.cov((xy - mean).T)
    _, vecs = np.linalg.eigh(cov)
    major = vecs[:, 1]
    minor = np.array([-major[1], major[0]])
    u, v = (xy - mean) @ major, (xy - mean) @ minor
    du, dv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
    centre = mean + du * major + dv * minor
    yaw = float(np.degrees(np.arctan2(major[1], major[0]))) % 180.0
    return float(centre[0]), float(centre[1]), float(np.ptp(u)), float(np.ptp(v)), yaw


def detect_cars(
    points: np.ndarray,
    config: LidarDetectorConfig | None = None,
    background: LidarBackground | None = None,
) -> list[LidarDetection]:
    """Car detections from (N, 3) rig-frame lidar points."""
    c = config or LidarDetectorConfig()
    pts = _band(points, c)
    if background is not None:
        pts = pts[~background.contains(pts)]
    labels = grid_clusters(pts[:, :2], c.cell)
    out = []
    for k in range(labels.max() + 1 if len(labels) else 0):
        obj = pts[labels == k]
        if len(obj) < c.min_points or obj[:, 2].max() - c.ground_z < c.min_height:
            continue
        cx, cy, length, width, yaw = fit_box(obj[:, :2])
        if not (c.min_length <= length <= c.max_length and width <= c.max_width):
            continue
        z_top = float(obj[:, 2].max() - c.ground_z)  # height above the road
        out.append(LidarDetection(cx, cy, length, width, yaw, len(obj), z_top))
    return out
