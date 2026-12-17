"""Lidar detector node: point cloud in, car positions out (v0.3c, T13b detector).

Topic in:  ``/lidar/points`` (sensor_msgs/PointCloud2, rig frame)
Topic out: ``/detections``   (geometry_msgs/PoseArray, one pose per car, same stamp)

Parameter ``background``: the empty-street recording (e.g.
/data/carla/c4/background). At start-up the node learns the road height and
the static background from it, exactly like the offline examples, and only
then subscribes, so the replay waits until the detector is ready.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import replace

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2

from sentinel_x.carla_sensors import SensorRun
from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
)
from sentinel_x_ros.convert import cloud_to_points, from_stamp, timing_summary, xy_to_poses
from sentinel_x_ros.replay_node import QOS

MAX_TIMINGS = 100_000  # callback times kept for the summary (about 3 h at 10 Hz)


class LidarDetector(Node):
    def __init__(self) -> None:
        super().__init__("lidar_detector")
        folder = self.declare_parameter("background", "").value
        if not folder:
            raise SystemExit("parameter 'background' is required (empty-street recording)")
        empty = SensorRun(folder)
        frames = [empty.lidar_points(empty.frame(k)) for k in range(0, len(empty), 2)]
        self.config = replace(LidarDetectorConfig(), ground_z=estimate_ground_z(frames))
        self.background = LidarBackground.build(iter(frames), self.config)
        z = self.config.ground_z
        self.get_logger().info(f"background from {len(frames)} frames, road z {z:.2f} m")
        self.ms: deque[float] = deque(maxlen=MAX_TIMINGS)  # bounded for long runs
        self.pub = self.create_publisher(PoseArray, "/detections", QOS)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, QOS)

    def on_cloud(self, msg: PointCloud2) -> None:
        start = time.perf_counter()
        dets = detect_cars(cloud_to_points(msg), self.config, self.background)
        xy = np.array([(d.x, d.y) for d in dets]).reshape(-1, 2)
        self.pub.publish(xy_to_poses(xy, from_stamp(msg.header.stamp)))
        self.ms.append((time.perf_counter() - start) * 1000)


def main() -> None:
    rclpy.init()
    node = LidarDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print(timing_summary("lidar_detector", node.ms), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
