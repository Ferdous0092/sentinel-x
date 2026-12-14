"""Measurement functions z = h(x) for the sensor types in v0.1.

Two models cover the cases we need:

* ``position``: the sensor reports the target's (px, py) directly. This is
  the usual output of a LiDAR or camera object detector after it has been
  projected into the vehicle frame. It is linear in the state.

* ``range_bearing``: the sensor reports distance and angle to the target,
  like a radar. It is *non-linear* in the state (sqrt and atan2), which is
  the reason the filter is an Extended Kalman Filter rather than a plain
  Kalman Filter.

Each sensor sits at a fixed mounting position in the world frame. v0.1 has
no ego-motion; a moving ego vehicle is a v0.2 (CARLA) topic.

Jacobians are intentionally not here yet: they belong with the EKF and get
their own finite-difference tests there.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

MeasurementModel = Literal["position", "range_bearing"]

#: Length of the measurement vector for each model.
MEASUREMENT_DIM: dict[str, int] = {"position": 2, "range_bearing": 2}


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle (radians) into [-pi, pi).

    Needed whenever angles are added or subtracted: a bearing of +179 deg plus
    2 deg of noise must become -179 deg, not 181 deg, or the filter would see a
    huge fake innovation.
    """
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def h_position(state: np.ndarray, sensor_pos: np.ndarray) -> np.ndarray:
    """Position measurement. ``sensor_pos`` is unused because positions are
    reported in the world frame; the argument keeps the signature identical
    to the other models so callers can treat all models the same way."""
    del sensor_pos  # unused, see docstring
    return np.array([state[0], state[1]], dtype=float)


def h_range_bearing(state: np.ndarray, sensor_pos: np.ndarray) -> np.ndarray:
    """Range (m) and bearing (rad, from the world x-axis) from the sensor to
    the target."""
    dx = state[0] - sensor_pos[0]
    dy = state[1] - sensor_pos[1]
    return np.array([np.hypot(dx, dy), np.arctan2(dy, dx)], dtype=float)


def measure(model: MeasurementModel, state: np.ndarray, sensor_pos: np.ndarray) -> np.ndarray:
    """Dispatch to the measurement function for ``model``."""
    if model == "position":
        return h_position(state, sensor_pos)
    if model == "range_bearing":
        return h_range_bearing(state, sensor_pos)
    raise ValueError(f"unknown measurement model: {model!r}")
