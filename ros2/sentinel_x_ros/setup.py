from glob import glob

from setuptools import setup

PACKAGE = "sentinel_x_ros"

setup(
    name=PACKAGE,
    version="1.0.1",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Soaib Ferdous",
    description="ROS 2 nodes for SENTINEL-X (replay, lidar detector, tracker).",
    license="MIT",
    entry_points={
        "console_scripts": [
            f"replay = {PACKAGE}.replay_node:main",
            f"lidar_detector = {PACKAGE}.lidar_detector_node:main",
            f"tracker = {PACKAGE}.tracker_node:main",
        ],
    },
)
