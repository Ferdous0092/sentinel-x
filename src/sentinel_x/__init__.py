"""SENTINEL-X: camera-lidar-radar fusion and multi-object tracking.

The core is pure Python with NumPy: a simulator for delayed and
mis-timestamped sensor data (``sentinel_x.sim``), EKF trackers and timing
methods (``ekf``, ``fixed_lag``, ``fault_isolation``), detectors for CARLA
lidar, camera and radar data, and the multi-target tracker (``mot``).
"""

__version__ = "1.0.1"
