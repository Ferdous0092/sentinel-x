"""Tests for camera-lidar fusion (T14c), with a synthetic camera."""

import numpy as np
import pytest

from sentinel_x.camera_detection import CameraDetection
from sentinel_x.carla_sensors import Camera, TruthBox
from sentinel_x.fusion import FusionConfig, fuse, ground_point, lidar_rect
from sentinel_x.lidar_detection import LidarDetection
from sentinel_x.mot import MotConfig, MultiTargetTracker

RIG = np.array([100.0, 50.0, 0.5])


def _camera(pitch_deg=-12.0, yaw_deg=0.0):
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    yaw = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    pitch = np.array([[np.cos(p), 0, -np.sin(p)], [0, 1, 0], [np.sin(p), 0, np.cos(p)]])
    m = np.eye(4)
    m[:3, :3] = yaw @ pitch
    m[:3, 3] = RIG + [0, 0, 4.0]
    K = np.array([[480.0, 0.0, 480.0], [0.0, 480.0, 270.0], [0.0, 0.0, 1.0]])
    return Camera(K, 960, 540, m, RIG)


def _lidar(x, y):
    return LidarDetection(x, y, 4.5, 1.8, 0.0, 50, 1.5)


def _box_for(cam, det, label="car", score=0.8):
    return CameraDetection(*lidar_rect(cam, det, 0.0), score, label)


def test_ground_point_of_the_image_centre():
    cam = _camera()
    x, y = ground_point(cam, 480.0, 270.0, 0.0)
    assert x == pytest.approx(4.0 / np.tan(np.radians(12.0)))
    assert y == pytest.approx(0.0, abs=1e-9)
    assert ground_point(cam, 480.0, 50.0, 0.0) is None  # above the horizon


def test_ground_point_inverts_the_projection():
    cam = _camera(yaw_deg=90.0)
    for target in ([3.0, -25.0, -0.6], [-4.0, -12.0, -0.6]):
        (uv,), _ = cam.project(np.array([target]))
        np.testing.assert_allclose(ground_point(cam, *uv, -0.6), target[:2], atol=1e-6)


def test_lidar_rect_only_in_the_camera_that_faces_it():
    det = _lidar(20.0, 0.0)
    assert lidar_rect(_camera(), det, 0.0) is not None
    assert lidar_rect(_camera(yaw_deg=180.0), det, 0.0) is None


def test_matched_detection_gets_the_camera_label():
    cam = _camera()
    det = _lidar(20.0, 0.0)
    (out,) = fuse([det], {"camera": [_box_for(cam, det, "truck", 0.7)]}, {"camera": cam}, 0.0)
    assert (out.source, out.label, out.score) == ("both", "truck", 0.7)
    assert (out.x, out.y) == (20.0, 0.0)  # the position stays the lidar's


def test_unconfirmed_lidar_detection_is_dropped_only_when_close_and_in_view():
    cams = {"camera": _camera()}
    near, far = _lidar(20.0, 0.0), _lidar(45.0, 0.0)
    behind = _lidar(-20.0, 0.0)  # no camera looks there
    kept = fuse([near, far, behind], {}, cams, 0.0)
    assert [d.source for d in kept] == ["lidar"] * 3
    strict = fuse([near, far, behind], {}, cams, 0.0, FusionConfig(drop_unconfirmed_m=30.0))
    assert [(d.x, d.source) for d in strict] == [(45.0, "lidar"), (-20.0, "lidar")]


def test_camera_only_detection_is_placed_on_the_road():
    cam = _camera()
    car = TruthBox(1, 30.0, 2.0, 0.0, 0.0, 0.0, 4.5, 1.8, (0.0, 0.0), 1.5)
    box = CameraDetection(*cam.box_rect(car), 0.9, "car")
    config = FusionConfig(camera_only=True)
    (out,) = fuse([], {"camera": [box]}, {"camera": cam}, 0.0, config)
    assert out.source == "camera" and out.label == "car"
    assert out.x == pytest.approx(30.0, abs=2.5)  # box bottom = near face of the car
    assert out.y == pytest.approx(2.0, abs=0.5)  # sideways is precise
    std, bias = out.noise
    assert std == pytest.approx(0.5 + np.hypot(out.x, out.y) ** 2 / 800.0)
    assert bias == 1.5
    assert fuse([], {"camera": [box]}, {"camera": cam}, 0.0) == []  # off by default


def test_camera_only_skips_parked_cars_and_duplicates():
    cam = _camera()
    car = TruthBox(1, 30.0, 2.0, 0.0, 0.0, 0.0, 4.5, 1.8, (0.0, 0.0), 1.5)
    box = CameraDetection(*cam.box_rect(car), 0.9, "car")
    config = FusionConfig(camera_only=True)
    static = {"camera": np.array([box.rect])}
    assert fuse([], {"camera": [box]}, {"camera": cam}, 0.0, config, static) == []
    # a lidar detection 1 m away explains it, even though the boxes do not overlap enough
    lid = LidarDetection(29.0, 2.0, 1.0, 1.0, 0.0, 5, 0.6)
    out = fuse([lid], {"camera": [box]}, {"camera": cam}, 0.0, config)
    assert [d.source for d in out] == ["lidar"]


def test_tracker_uses_the_per_detection_noise():
    tracker = MultiTargetTracker(MotConfig(radial_std=0.5, sideways_std=0.1, radial_bias=0.4))
    z, R = tracker.measurement(np.array([0.0, 10.0]), radial_std=3.0, radial_bias=1.5)
    np.testing.assert_allclose(z, [0.0, 11.5])
    np.testing.assert_allclose(R, np.diag([0.1**2, 3.0**2]), atol=1e-12)
    with pytest.raises(ValueError, match="one entry per detection"):
        tracker.step(0.0, np.array([[1.0, 2.0]]), noise=[])
    tracker.step(0.0, np.array([[1.0, 2.0], [30.0, 0.0]]), noise=[None, (3.0, 1.5)])
    assert len(tracker.tracks) == 2
