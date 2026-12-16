"""Replay node: publishes a CARLA recording's lidar as if the sensor were live (v0.3c).

Topic out: ``/lidar/points`` (sensor_msgs/PointCloud2, float64 x y z in the
rig frame, stamped with the RECORDING time). One lidar frame every 0.1 s
(10 Hz, every 2nd tick of the 20 Hz recording, as in the offline examples).

Parameters:
  run    folder of the recording, e.g. /data/carla/c4/run1
  rate   1.0 = real time (10 Hz); 2.0 = twice as fast
  wait_for  topics that must have a subscriber before the first frame is
            sent, so no frame is lost while the other nodes start up
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2

from sentinel_x.carla_sensors import SensorRun
from sentinel_x_ros.convert import points_to_cloud

# reliable delivery and a deep queue: a slow subscriber gets every frame late
# rather than missing frames (we compare against the offline pipeline)
QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)


class Replay(Node):
    def __init__(self) -> None:
        super().__init__("replay")
        run = self.declare_parameter("run", "").value
        rate = float(self.declare_parameter("rate", 1.0).value)
        self.wait_for = list(self.declare_parameter("wait_for", ["/lidar/points"]).value)
        if not run:
            raise SystemExit("parameter 'run' is required, e.g. -p run:=/data/carla/c4/run1")
        self.run = SensorRun(run)
        self.ticks = list(range(0, len(self.run), 2))
        self.next = 0
        self.done = False
        self.pub = self.create_publisher(PointCloud2, "/lidar/points", QOS)
        self.timer = self.create_timer(0.1 / rate, self.tick)
        self.get_logger().info(f"{run}: {len(self.ticks)} lidar frames at {10 * rate:g} Hz")

    def ready(self) -> bool:
        return all(self.count_subscribers(topic) > 0 for topic in self.wait_for)

    def tick(self) -> None:
        if self.next == 0 and not self.ready():
            return  # nodes still starting up: wait, send nothing
        frame = self.run.frame(self.ticks[self.next])
        self.pub.publish(points_to_cloud(self.run.lidar_points(frame), frame.t_s))
        self.next += 1
        if self.next == len(self.ticks):
            self.get_logger().info(f"replayed {self.next} frames, done")
            self.done = True


def main() -> None:
    rclpy.init()
    node = Replay()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
