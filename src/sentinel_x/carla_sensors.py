"""Read a CARLA sensor recording and bring it into the rig frame (T11).

``scripts/carla_record_sensors.py`` (CARLA venv) stores raw sensor data in
each sensor's own frame. This module is the one place that converts it, so
the conversion is tested and every later step (clustering, detection,
association) works in one frame: the rig frame of T08.

Frames, stated once:

* CARLA world: LEFT-handed, x forward, y right, z up, metres.
* Sensor frame: the same handedness, x along the sensor's view direction.
  The recorder saves each sensor's 4x4 sensor-to-world matrix, so this module
  never has to know CARLA's rotation conventions.
* Rig frame (the project's): RIGHT-handed, origin at the pole's foot on the
  road, axes parallel to the world's, y = -y_world. Identical to truth.csv.

Numpy only: the project core never imports CARLA (ADR-0001).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SensorFrame:
    """Everything the sensors produced at one tick, still in sensor frames."""

    index: int
    t_s: float
    lidar: np.ndarray  # (N, 4) x, y, z, intensity in the lidar frame
    radar: np.ndarray  # (M, 4) depth, azimuth, altitude, velocity (m, rad, rad, m/s)
    camera_path: Path | None  # front camera PNG for this tick, if one was saved
    camera_paths: dict[str, Path] = field(default_factory=dict)  # every camera's PNG (T14)


@dataclass(frozen=True)
class TruthBox:
    """A car's true footprint at one tick, in the rig frame."""

    actor_id: int
    x: float
    y: float
    yaw_deg: float  # counter-clockwise, rig frame
    vx: float
    vy: float
    length: float
    width: float
    center_offset: tuple[float, float]  # box centre relative to the actor origin, actor frame
    height: float = 1.5  # box height (m); the box stands on the road

    def corners(self) -> np.ndarray:
        """(4, 2) footprint corners, counter-clockwise."""
        c, s = np.cos(np.radians(self.yaw_deg)), np.sin(np.radians(self.yaw_deg))
        rot = np.array([[c, -s], [s, c]])
        hl, hw = self.length / 2, self.width / 2
        local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]]) + self.center_offset
        return local @ rot.T + [self.x, self.y]

    def corners_3d(self, ground_z: float = 0.0) -> np.ndarray:
        """(8, 3) box corners in the rig frame: 4 on the road, then 4 on the roof."""
        foot = self.corners()
        bottom = np.column_stack([foot, np.full(4, ground_z)])
        top = np.column_stack([foot, np.full(4, ground_z + self.height)])
        return np.vstack([bottom, top])


class SensorRun:
    """One recording folder written by ``scripts/carla_record_sensors.py``."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        meta_path = self.folder / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"{meta_path} not found: is this a sensor recording?")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.frame_paths = sorted((self.folder / "frames").glob("*.npz"))
        if not self.frame_paths:
            raise ValueError(f"{self.folder}: no frames")
        self.rig_location = np.asarray(self.meta["rig_location_carla"], dtype=float)
        self._truth: dict[float, list[TruthBox]] | None = None

    def __len__(self) -> int:
        return len(self.frame_paths)

    def sensor_to_world(self, sensor: str) -> np.ndarray:
        return np.asarray(self.meta["sensors"][sensor]["sensor_to_world"], dtype=float)

    def frame(self, index: int) -> SensorFrame:
        path = self.frame_paths[index]
        with np.load(path) as data:
            t_s, lidar, radar = float(data["t_s"]), data["lidar"], data["radar"]
        pngs = {c: self.folder / c / f"{path.stem}.png" for c in self.camera_names}
        pngs = {c: p for c, p in pngs.items() if p.is_file()}
        return SensorFrame(index, t_s, lidar, radar, pngs.get("camera"), pngs)

    @property
    def camera_names(self) -> list[str]:
        """Cameras in this recording: ["camera"] before T14, four with --cameras 4."""
        return list(self.meta.get("cameras", ["camera"]))

    def lidar_points(self, frame: SensorFrame) -> np.ndarray:
        """(N, 3) lidar points in the rig frame."""
        return to_rig(frame.lidar[:, :3], self.sensor_to_world("lidar"), self.rig_location)

    def camera(self, name: str = "camera") -> Camera:
        """The pinhole camera model of one camera of this recording (T14)."""
        intr = self.meta["camera_intrinsics"]
        return Camera(
            np.asarray(intr["K"], dtype=float),
            int(intr["width"]),
            int(intr["height"]),
            self.sensor_to_world(name),
            self.rig_location,
        )

    def radar_points(self, frame: SensorFrame) -> np.ndarray:
        """(M, 3) radar detections in the rig frame (velocity is radial, see frame.radar)."""
        xyz = radar_to_cartesian(frame.radar)
        return to_rig(xyz, self.sensor_to_world("radar"), self.rig_location)

    def truth(self, t_s: float) -> list[TruthBox]:
        """True boxes of all cars at the tick closest to ``t_s``."""
        if self._truth is None:
            self._truth = self._load_truth()
        times = np.fromiter(self._truth, dtype=float)
        nearest = float(times[np.argmin(np.abs(times - t_s))])
        return self._truth[nearest]

    def _load_truth(self) -> dict[float, list[TruthBox]]:
        sizes = self.meta["vehicles"]
        out: dict[float, list[TruthBox]] = {}
        with (self.folder / "truth.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                info = sizes[r["actor_id"]]
                ex, ey, ez = info["extent_m"]
                cx, cy, _ = info["box_center_m"]
                out.setdefault(float(r["t_s"]), []).append(
                    TruthBox(
                        int(r["actor_id"]),
                        float(r["x_m"]),
                        float(r["y_m"]),
                        float(r["yaw_deg"]),
                        float(r["vx_mps"]),
                        float(r["vy_mps"]),
                        2 * ex,
                        2 * ey,
                        (cx, -cy),  # actor frame is left-handed too
                        2 * ez,
                    )
                )
        return out


def to_rig(points: np.ndarray, sensor_to_world: np.ndarray, rig_location: np.ndarray) -> np.ndarray:
    """Sensor-frame points (N, 3) -> rig frame (N, 3).

    world = M @ [x, y, z, 1]; then shift to the rig and flip y (left- to
    right-handed), the same rule as truth.csv.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    world = pts @ sensor_to_world[:3, :3].T + sensor_to_world[:3, 3]
    rel = world - rig_location
    rel[:, 1] *= -1.0
    return rel


def from_rig(
    points: np.ndarray, sensor_to_world: np.ndarray, rig_location: np.ndarray
) -> np.ndarray:
    """Rig-frame points (N, 3) -> sensor frame (N, 3); the inverse of ``to_rig``."""
    rel = np.asarray(points, dtype=float).reshape(-1, 3).copy()
    rel[:, 1] *= -1.0
    world = rel + rig_location
    rot, trans = sensor_to_world[:3, :3], sensor_to_world[:3, 3]
    return (world - trans) @ rot  # rot is orthonormal, so its inverse is its transpose


@dataclass(frozen=True)
class Camera:
    """Pinhole camera (T14): rig-frame points -> pixel coordinates.

    CARLA's camera frame is x forward (depth), y right, z up. The image has
    u to the right and v DOWN, so u = cx + f * y / x and v = cy - f * z / x.
    """

    K: np.ndarray  # 3x3 intrinsics [[f, 0, cx], [0, f, cy], [0, 0, 1]]
    width: int
    height: int
    sensor_to_world: np.ndarray
    rig_location: np.ndarray

    def project(self, points_rig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) pixel coordinates (u, v) and (N,) depth in metres.

        Points behind the camera get depth <= 0 and meaningless pixels: check
        the depth before using them.
        """
        cam = from_rig(points_rig, self.sensor_to_world, self.rig_location)
        depth = cam[:, 0]
        safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        u = self.K[0, 2] + self.K[0, 0] * cam[:, 1] / safe
        v = self.K[1, 2] - self.K[1, 1] * cam[:, 2] / safe
        return np.column_stack([u, v]), depth

    def box_rect(self, box: TruthBox, ground_z: float = 0.0, min_depth: float = 1.0):
        """The 2-D image rectangle (u0, v0, u1, v1) around a car's 3-D box.

        None if part of the box is closer than ``min_depth`` (behind or
        beside the camera) or the box is completely outside the image. A box
        that is only partly in the image is clipped to the image border.
        """
        uv, depth = self.project(box.corners_3d(ground_z))
        if np.any(depth < min_depth):
            return None
        u0, v0 = uv.min(axis=0)
        u1, v1 = uv.max(axis=0)
        if u1 < 0 or v1 < 0 or u0 >= self.width or v0 >= self.height:
            return None
        return (
            float(max(u0, 0.0)),
            float(max(v0, 0.0)),
            float(min(u1, self.width - 1.0)),
            float(min(v1, self.height - 1.0)),
        )


def radar_to_cartesian(radar: np.ndarray) -> np.ndarray:
    """(M, 4) depth, azimuth, altitude, velocity -> (M, 3) x, y, z in the radar frame.

    CARLA adds azimuth to the sensor's yaw and altitude to its pitch, so in
    the (left-handed) sensor frame a positive azimuth points to +y (right).
    """
    r = np.asarray(radar, dtype=float).reshape(-1, 4)
    depth, az, alt = r[:, 0], r[:, 1], r[:, 2]
    return np.column_stack(
        [depth * np.cos(alt) * np.cos(az), depth * np.cos(alt) * np.sin(az), depth * np.sin(alt)]
    )
