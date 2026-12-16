"""Whole lidar pipeline: replay -> lidar_detector -> tracker (v0.3c).

    ros2 launch sentinel_x_ros pipeline.launch.py run:=/data/carla/c4/run1 \
        background:=/data/carla/c4/background tracks_file:=/results/run1_tracks_ros.txt

Everything stops 2 s after the replay has sent its last frame.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown, TimerAction
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    args = {
        "run": "",
        "background": "",
        "tracks_file": "",
        "rate": "1.0",
    }
    arg = {name: LaunchConfiguration(name) for name in args}
    replay = Node(
        package="sentinel_x_ros",
        executable="replay",
        output="screen",
        parameters=[
            {"run": arg["run"], "rate": arg["rate"], "wait_for": ["/lidar/points", "/detections"]}
        ],  # fmt: skip
    )
    return LaunchDescription(
        [DeclareLaunchArgument(name, default_value=value) for name, value in args.items()]
        + [
            replay,
            Node(
                package="sentinel_x_ros",
                executable="lidar_detector",
                output="screen",
                parameters=[{"background": arg["background"]}],
            ),
            Node(
                package="sentinel_x_ros",
                executable="tracker",
                output="screen",
                parameters=[{"tracks_file": arg["tracks_file"]}],
            ),
            RegisterEventHandler(
                OnProcessExit(
                    target_action=replay,
                    on_exit=[TimerAction(period=2.0, actions=[Shutdown(reason="replay done")])],
                )
            ),
        ]
    )
