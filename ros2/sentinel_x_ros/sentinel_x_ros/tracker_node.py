"""Tracker node: detections in, tracks out (v0.3c, T13c multi-target tracker).

Topic in:  ``/detections`` (geometry_msgs/PoseArray, rig frame)
Topic out: ``/tracks``     (visualization_msgs/MarkerArray: sphere + ID per
                            confirmed track, for RViz)

Parameter ``tracks_file`` (optional): also write every reported track to a
text file in the v0.3a parity format (``t id x y vx vy``), so
``examples/compare_parity.py --other ros`` can check that the ROS pipeline
gives the same tracks as the offline Python pipeline.
"""

from __future__ import annotations

import time
from collections import deque

import rclpy
from geometry_msgs.msg import PoseArray
from rclpy.node import Node
from visualization_msgs.msg import MarkerArray

from sentinel_x.mot import MotConfig, MultiTargetTracker
from sentinel_x.parity import track_line
from sentinel_x_ros.convert import from_stamp, poses_to_xy, timing_summary, tracks_to_markers
from sentinel_x_ros.replay_node import QOS

MAX_TIMINGS = 100_000  # callback times kept for the summary (about 3 h at 10 Hz)


class Tracker(Node):
    def __init__(self) -> None:
        super().__init__("tracker")
        path = self.declare_parameter("tracks_file", "").value
        self.out = open(path, "w", encoding="utf-8") if path else None  # noqa: SIM115
        # no per-track history or deleted tracks: memory stays bounded in a live node
        self.tracker = MultiTargetTracker(MotConfig(), keep_history=False, keep_finished=False)
        self.ms: deque[float] = deque(maxlen=MAX_TIMINGS)  # bounded for long runs
        self.pub = self.create_publisher(MarkerArray, "/tracks", QOS)
        self.create_subscription(PoseArray, "/detections", self.on_detections, QOS)

    def on_detections(self, msg: PoseArray) -> None:
        start = time.perf_counter()
        t = from_stamp(msg.header.stamp)
        tracks = self.tracker.step(t, poses_to_xy(msg))
        self.pub.publish(tracks_to_markers(tracks, t))
        self.ms.append((time.perf_counter() - start) * 1000)
        if self.out:
            for trk in tracks:
                self.out.write(track_line((t, trk.track_id, *(float(v) for v in trk.x))))
            self.out.flush()


def main() -> None:
    rclpy.init()
    node = Tracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print(timing_summary("tracker", node.ms), flush=True)
        if node.out:
            node.out.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
