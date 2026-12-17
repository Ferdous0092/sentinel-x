"""Camera-lidar fusion at the detection level.

Each lidar frame (10 Hz) comes with four camera images taken at the same
tick. Fusion happens BEFORE the tracker ("late fusion of detections"):

1. **Project** every lidar detection's 3-D box into every camera (T14a
   geometry) to get the rectangle where the camera should see it.
2. **Match** lidar rectangles with YOLOX boxes in each camera: Hungarian
   method on IoU, a pair counts if IoU >= ``iou_min``.
3. The result is one list of fused detections:

   * ``both``: lidar position (precise) + camera class (car/truck/bus) and
     score. The camera confirms that the lidar object is a vehicle.
   * ``lidar``: no camera match. Either the camera missed it, or it is a
     lidar ghost. Optional ``drop_unconfirmed_m``: drop such detections when
     they are closer than this, because there the camera almost never misses
     a visible car (93-99 % recall within 15 m on the camera test runs).
   * ``camera``: optional (``camera_only``). A YOLOX box with no lidar
     partner, e.g. a far car with too few lidar points. Its position comes
     from the camera alone: the bottom centre of the box is assumed to touch
     the road, and the viewing ray through that pixel is intersected with
     the road plane ("flat-ground ranging"). This is precise sideways but
     poor in range, and the error grows with the square of the distance, so
     it gets a large radial standard deviation in the tracker.

Static camera boxes (parked cars, which CARLA keeps as part of the map and
which the lidar background already removes) are given per camera as
``static_rects`` and never become camera-only detections.

Numpy only; the camera boxes come from ``sentinel_x.camera_detection``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sentinel_x.association import hungarian
from sentinel_x.camera_detection import CameraDetection, iou
from sentinel_x.carla_sensors import Camera, TruthBox, to_rig
from sentinel_x.lidar_detection import LidarDetection


@dataclass(frozen=True)
class FusionConfig:
    iou_min: float = 0.3  # projected truth boxes are loose; lidar boxes are looser still
    camera_only: bool = False  # add camera boxes that no lidar detection explains
    camera_only_max_m: float = 60.0
    camera_radial_std_base: float = 0.5  # radial std = base + d^2 / per_m2  (m)
    camera_radial_std_per_m2: float = 800.0
    camera_radial_bias: float = 1.5  # box bottom = near face of the car; centre is further out
    duplicate_m: float = 3.0  # camera-only box this close to a lidar detection = same car
    drop_unconfirmed_m: float | None = None  # drop lidar-only detections closer than this


@dataclass(frozen=True)
class FusedDetection:
    x: float
    y: float
    source: str  # "both", "lidar" or "camera"
    label: str | None = None  # camera class, if a camera saw it
    score: float = 0.0
    noise: tuple[float, float] | None = None  # (radial_std, radial_bias) for the tracker


def lidar_rect(camera: Camera, det: LidarDetection, ground_z: float):
    """Image rectangle of a lidar detection's box (None if not in this camera)."""
    box = TruthBox(
        -1, det.x, det.y, det.yaw_deg, 0.0, 0.0, det.length, det.width, (0.0, 0.0),
        max(det.z_top, 0.5),
    )  # fmt: skip
    return camera.box_rect(box, ground_z)


def ground_point(camera: Camera, u: float, v: float, ground_z: float):
    """Rig-frame (x, y) where the viewing ray through pixel (u, v) hits the road.

    None if the ray points at or above the horizon (it never reaches the road).
    """
    f_u, f_v = camera.K[0, 0], camera.K[1, 1]
    c_u, c_v = camera.K[0, 2], camera.K[1, 2]
    # a point 1 m in front of the camera on that ray, in the camera frame
    ray_cam = np.array([[0.0, 0.0, 0.0], [1.0, (u - c_u) / f_u, -(v - c_v) / f_v]])
    origin, ahead = to_rig(ray_cam, camera.sensor_to_world, camera.rig_location)
    direction = ahead - origin
    if direction[2] >= -1e-9:
        return None
    s = (ground_z - origin[2]) / direction[2]
    hit = origin + s * direction
    return float(hit[0]), float(hit[1])


def fuse(
    lidar: list[LidarDetection],
    camera_boxes: dict[str, list[CameraDetection]],
    cameras: dict[str, Camera],
    ground_z: float,
    config: FusionConfig | None = None,
    static_rects: dict[str, np.ndarray] | None = None,
) -> list[FusedDetection]:
    """Fuse one frame of lidar detections with the camera boxes of the same tick."""
    c = config or FusionConfig()
    static_rects = static_rects or {}
    label: dict[int, tuple[str, float]] = {}  # lidar index -> best camera (label, score)
    in_view: set[int] = set()  # lidar detections that some camera should see
    leftovers: list[tuple[str, CameraDetection]] = []
    for name, cam in cameras.items():
        boxes = camera_boxes.get(name, [])
        idx, rects = [], []
        for i, det in enumerate(lidar):
            r = lidar_rect(cam, det, ground_z)
            if r is not None:
                idx.append(i)
                rects.append(r)
        in_view.update(idx)
        overlap = iou(
            np.array(rects).reshape(-1, 4), np.array([b.rect for b in boxes]).reshape(-1, 4)
        )
        cost = np.where(overlap >= c.iou_min, 1.0 - overlap, np.inf)
        used = set()
        for a, b in hungarian(cost):
            i, box = idx[a], boxes[b]
            used.add(b)
            if i not in label or box.score > label[i][1]:
                label[i] = (box.label, box.score)
        leftovers += [(name, box) for b, box in enumerate(boxes) if b not in used]

    out: list[FusedDetection] = []
    for i, det in enumerate(lidar):
        if i in label:
            out.append(FusedDetection(det.x, det.y, "both", *label[i]))
            continue
        close = np.hypot(det.x, det.y) < (c.drop_unconfirmed_m or 0.0)
        if c.drop_unconfirmed_m is not None and close and i in in_view:
            continue  # the camera should have seen it, and did not: probably a ghost
        out.append(FusedDetection(det.x, det.y, "lidar"))

    if c.camera_only:
        lidar_xy = np.array([[d.x, d.y] for d in lidar]).reshape(-1, 2)
        for name, box in leftovers:
            st = static_rects.get(name, np.zeros((0, 4)))
            if len(st) and iou(np.array([box.rect]), st).max() >= 0.5:
                continue  # a parked car: part of the scene, like the lidar background
            xy = ground_point(cameras[name], (box.u0 + box.u1) / 2, box.v1, ground_z)
            if xy is None:
                continue
            d = float(np.hypot(*xy))
            if d > c.camera_only_max_m:
                continue
            cam_xy = [[o.x, o.y] for o in out if o.source == "camera"]
            taken = np.vstack([lidar_xy, np.array(cam_xy).reshape(-1, 2)])
            if len(taken) and np.min(np.hypot(*(taken - xy).T)) < c.duplicate_m:
                continue  # the same car, already in the list
            std = c.camera_radial_std_base + d * d / c.camera_radial_std_per_m2
            out.append(
                FusedDetection(*xy, "camera", box.label, box.score, (std, c.camera_radial_bias))
            )
    return out
