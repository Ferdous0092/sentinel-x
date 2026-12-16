"""Conversions between ROS 2 messages and numpy arrays (no node, easy to test).

Points and positions are sent as float64, so a value read back from a message
is exactly the value that was put in: the ROS pipeline can then be checked
against the offline Python pipeline number for number.
"""

from __future__ import annotations

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

FRAME_ID = "rig"  # the pole's frame: x forward, y left, z up (see carla_sensors.to_rig)
XYZ64 = [
    PointField(name=n, offset=8 * i, datatype=PointField.FLOAT64, count=1)
    for i, n in enumerate("xyz")
]


def to_stamp(t_s: float) -> Time:
    """Recording time in seconds -> ROS time (whole seconds + nanoseconds)."""
    ns = int(round(t_s * 1e9))
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def from_stamp(stamp: Time) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def header(t_s: float) -> Header:
    return Header(stamp=to_stamp(t_s), frame_id=FRAME_ID)


def points_to_cloud(points: np.ndarray, t_s: float) -> PointCloud2:
    """(N, 3) rig-frame points -> PointCloud2 with float64 x, y, z."""
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    return point_cloud2.create_cloud(header(t_s), XYZ64, pts)


def cloud_to_points(cloud: PointCloud2) -> np.ndarray:
    """PointCloud2 with x, y, z -> (N, 3) float64."""
    data = point_cloud2.read_points_numpy(cloud, field_names=("x", "y", "z"))
    return np.asarray(data, dtype=np.float64).reshape(-1, 3)


def xy_to_poses(xy: np.ndarray, t_s: float) -> PoseArray:
    """(K, 2) detections -> PoseArray (z = 0, no orientation)."""
    msg = PoseArray(header=header(t_s))
    for x, y in np.asarray(xy, dtype=float).reshape(-1, 2):
        pose = Pose()
        pose.position.x, pose.position.y = float(x), float(y)
        pose.orientation.w = 1.0
        msg.poses.append(pose)
    return msg


def poses_to_xy(msg: PoseArray) -> np.ndarray:
    return np.array([(p.position.x, p.position.y) for p in msg.poses], dtype=float).reshape(-1, 2)


def tracks_to_markers(tracks, t_s: float) -> MarkerArray:
    """Confirmed tracks -> a sphere and an ID label each, for RViz.

    Every frame starts with a DELETEALL marker, so tracks that ended disappear.
    """
    out = MarkerArray(markers=[Marker(header=header(t_s), action=Marker.DELETEALL)])
    for trk in tracks:
        x, y = float(trk.x[0]), float(trk.x[1])
        for kind in (Marker.SPHERE, Marker.TEXT_VIEW_FACING):
            m = Marker(header=header(t_s), ns="tracks", type=kind, action=Marker.ADD)
            m.id = 2 * int(trk.track_id) + (kind == Marker.TEXT_VIEW_FACING)
            m.pose.position.x, m.pose.position.y = x, y
            m.pose.position.z = 1.0 if kind == Marker.SPHERE else 2.5
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 1.5 if kind == Marker.SPHERE else 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.6, 1.0, 0.8
            m.text = str(trk.track_id) if kind == Marker.TEXT_VIEW_FACING else ""
            out.markers.append(m)
    return out


def timing_summary(name: str, ms: list[float]) -> str:
    """'name: N frames, mean / p95 / max ms' for the log at the end of a run."""
    if not ms:
        return f"{name}: no frames"
    v = np.asarray(ms)
    return (
        f"{name}: {len(v)} frames, callback mean {v.mean():.2f} ms, "
        f"p95 {np.percentile(v, 95):.2f} ms, max {v.max():.2f} ms"
    )
