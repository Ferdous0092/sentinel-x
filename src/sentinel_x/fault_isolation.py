"""Tell a wrong clock apart from a noisy sensor (T10, hypothesis H5 / C5).

Why it is possible
------------------
Suppose a sensor's clock is off by ``delta`` seconds: it captures at true time
t but stamps the data t + delta. The filter predicts the target to t + delta,
where it has moved on by ``velocity * delta``. So the innovation is

    y = z - h(x_pred)  ~  -J * delta + noise,      J = H @ [vx, vy, 0, 0]

The error points along the target's motion and grows with its speed. Extra
sensor NOISE has no such pattern: it is zero-mean and does not care how fast
the target moves. So regressing y on -J separates the two:

* a clock offset shows up as a consistent ``delta`` that is clearly non-zero,
* noise shows up as innovations that stay too large AFTER the ``-J * delta``
  part is removed.

The estimate is weighted least squares with exponential forgetting, so it
follows a fault that starts and stops:

    A = sum w_k J_k^T S_k^-1 J_k        (information about delta)
    b = sum w_k J_k^T S_k^-1 (-y_k)
    delta_hat = b / A

With weights w_k = forget^(n-k), Var(b) = sum w_k^2 J^T S^-1 J = C, so the
standard error of delta_hat is sqrt(C) / A. A target that stands still gives
J = 0 and therefore no information: the monitor then says nothing, which is
correct, because a clock error does no harm to a target that does not move.

Limits (stated in the README): one constant offset per sensor, first-order in
delta, and it needs other, correctly timed sensors. If every sensor has the
same offset, that is just a delay and nothing can see it (nor needs to).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClockMonitor:
    """Running estimate of one sensor's APPARENT clock offset.

    "Apparent" because the innovations compare the sensor with the fused
    state, and the fused state is itself pulled a little by a faulty sensor.
    :class:`ClockIsolator` turns apparent offsets into relative ones.

    Args:
        forget: Weight kept per update (0..1). 0.97 at ~30 updates/s means
            the memory is about one second.
    """

    forget: float = 0.97
    A: float = 0.0
    b: float = 0.0
    C: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.forget < 1:
            raise ValueError("forget must be in (0, 1)")

    def update(self, y: np.ndarray, J: np.ndarray, S: np.ndarray) -> None:
        """Add one innovation ``y`` with timing direction ``J`` and covariance ``S``."""
        S_inv = np.linalg.inv(S)
        a = float(J @ S_inv @ J)
        u = float(J @ S_inv @ (-np.asarray(y, dtype=float)))
        f = self.forget
        self.A = f * self.A + a
        self.b = f * self.b + u
        self.C = f * f * self.C + a

    @property
    def delta(self) -> float:
        """Estimated apparent clock offset in seconds (0 before any information)."""
        return self.b / self.A if self.A > 0 else 0.0

    @property
    def std(self) -> float:
        """Standard error of :attr:`delta` in seconds (inf with no information)."""
        return float(np.sqrt(self.C)) / self.A if self.A > 0 else float("inf")


@dataclass
class ClockIsolator:
    """Decide which sensor, if any, has a wrong clock.

    Each sensor's apparent offset is measured against the MEDIAN apparent
    offset of all sensors that have enough information. When a lidar runs
    40 ms late, the fused state drifts a little towards it, so the correct
    camera and radar look a few ms "early". The median is one of the correct
    sensors, so subtracting it removes that drift. This assumes most sensors
    have a correct clock. With fewer than three informed sensors there is no
    majority, and each sensor is judged on its apparent offset alone.

    Args:
        sensor_ids: The sensors to watch.
        forget: See :class:`ClockMonitor`.
        z_threshold: How many standard errors the relative offset must be
            from zero before the sensor is flagged.
        z_release: A flagged sensor is only cleared when its offset falls
            below this many standard errors (hysteresis, so the flag does
            not flicker on and off near the threshold).
        min_offset_s: Ignore offsets smaller than this even if significant
            (a few ms of clock error is harmless at road speeds).
        min_information: Do not judge a sensor before it has collected this
            much information A (1/s^2); a target that stands still gives none.
    """

    sensor_ids: tuple[str, ...]
    forget: float = 0.97
    z_threshold: float = 4.0
    z_release: float = 2.0
    min_offset_s: float = 0.005
    min_information: float = 50.0

    def __post_init__(self) -> None:
        if not 0 < self.z_release <= self.z_threshold:
            raise ValueError("need 0 < z_release <= z_threshold")
        self.monitors = {sid: ClockMonitor(self.forget) for sid in self.sensor_ids}
        self._flagged = {sid: False for sid in self.sensor_ids}

    def update(self, sensor_id: str, y: np.ndarray, J: np.ndarray, S: np.ndarray) -> None:
        """Add one innovation of ``sensor_id`` and re-judge that sensor."""
        self.monitors[sensor_id].update(y, J, S)
        self._flagged[sensor_id] = self._judge(sensor_id)

    def _reference(self) -> tuple[float, float]:
        """Median apparent offset of the informed sensors, and its std.

        A plain median on purpose: weighting by precision would let the most
        precise sensor become the reference even when IT is the faulty one
        (tried in T10; it then blamed the two correct sensors).
        """
        informed = sorted(
            (m.delta, m.std) for m in self.monitors.values() if m.A >= self.min_information
        )
        if len(informed) < 3:
            return 0.0, 0.0
        mid = len(informed) // 2
        if len(informed) % 2:
            return informed[mid]
        (d1, s1), (d2, s2) = informed[mid - 1], informed[mid]
        return (d1 + d2) / 2, 0.5 * float(np.hypot(s1, s2))

    def offset(self, sensor_id: str) -> tuple[float, float]:
        """(relative offset, its std) in seconds for one sensor."""
        m = self.monitors[sensor_id]
        ref, ref_std = self._reference()
        return m.delta - ref, float(np.hypot(m.std, ref_std))

    def clock_fault(self, sensor_id: str) -> bool:
        """True while the sensor is flagged as having a wrong clock."""
        return self._flagged[sensor_id]

    def _judge(self, sensor_id: str) -> bool:
        if self.monitors[sensor_id].A < self.min_information:
            return False
        d, sd = self.offset(sensor_id)
        z = self.z_release if self._flagged[sensor_id] else self.z_threshold
        return abs(d) >= self.min_offset_s and abs(d) >= z * sd


def timing_direction(H: np.ndarray, x: np.ndarray) -> np.ndarray:
    """J = H @ [vx, vy, 0, 0]: how the measurement moves per second of clock error."""
    return H @ np.array([x[2], x[3], 0.0, 0.0])
