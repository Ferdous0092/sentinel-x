"""Message conversions (v0.3c). Runs inside the ROS 2 Docker image (needs rclpy messages)."""

import numpy as np
import pytest

from sentinel_x_ros.convert import (
    cloud_to_points,
    from_stamp,
    points_to_cloud,
    poses_to_xy,
    to_stamp,
    tracks_to_markers,
    xy_to_poses,
)


def test_points_survive_a_point_cloud_exactly():
    pts = np.random.default_rng(0).normal(0.0, 30.0, (1000, 3))
    cloud = points_to_cloud(pts, 12.35)
    assert cloud.header.frame_id == "rig" and cloud.width * cloud.height == 1000
    np.testing.assert_array_equal(cloud_to_points(cloud), pts)  # float64: bit for bit


def test_empty_cloud_and_empty_detections():
    assert cloud_to_points(points_to_cloud(np.zeros((0, 3)), 0.0)).shape == (0, 3)
    assert poses_to_xy(xy_to_poses(np.zeros((0, 2)), 0.0)).shape == (0, 2)


def test_detections_survive_a_pose_array_exactly():
    xy = np.array([[1.5, -2.25], [40.123456789, 7.0]])
    msg = xy_to_poses(xy, 3.0)
    np.testing.assert_array_equal(poses_to_xy(msg), xy)


@pytest.mark.parametrize("t", [0.0, 0.05, 12.35, 29.95, 1234.5678])
def test_stamp_round_trip_within_a_nanosecond(t):
    stamp = to_stamp(t)
    assert 0 <= stamp.nanosec < 1_000_000_000
    assert from_stamp(stamp) == pytest.approx(t, abs=1e-9)


def test_markers_one_sphere_and_one_label_per_track():
    class Track:
        def __init__(self, track_id, x, y):
            self.track_id, self.x = track_id, np.array([x, y, 0.0, 0.0])

    msg = tracks_to_markers([Track(3, 1.0, 2.0), Track(7, -5.0, 4.0)], 1.0)
    assert len(msg.markers) == 1 + 2 * 2  # DELETEALL first
    ids = [m.id for m in msg.markers[1:]]
    assert len(set(ids)) == 4
    assert {m.text for m in msg.markers[1:]} == {"", "3", "7"}
