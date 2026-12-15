"""Constant-velocity Extended Kalman Filter and the B1 baseline tracker (T04).

Options added later: C1 timestamp covariance (T06), B2 adaptive noise (T07),
C5 clock-fault isolation (T10, see :mod:`sentinel_x.fault_isolation`).

The filter keeps a Gaussian belief about one target: a mean ``x`` (4,) =
[px, py, vx, vy] and a covariance ``P`` (4, 4). Two steps repeat:

* predict: move the belief forward in time with the motion model.
  Uncertainty grows.
* update: correct the belief with a measurement. Uncertainty shrinks.

``predict`` and ``update`` are the heart of the project. They are written by
hand on purpose (no filter library), so every line can be explained.

The tracker at the bottom (:class:`B1Tracker`) is baseline B1: it processes
events in arrival order and DROPS any event whose timestamp is older than
the filter's current time (an out-of-sequence measurement, OOSM). T05
replaces the dropping with proper OOSM handling and compares the two.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np

from sentinel_x.events import MeasurementEvent, ns_to_seconds
from sentinel_x.fault_isolation import ClockIsolator, timing_direction
from sentinel_x.measurement_models import measure, wrap_angle
from sentinel_x.motion_models import STATE_DIM, cv_process_noise, cv_transition_matrix

# ---------------------------------------------------------------------------
# The two Kalman steps
# ---------------------------------------------------------------------------


def predict(x: np.ndarray, P: np.ndarray, dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Kalman prediction over ``dt`` seconds with the constant-velocity model.

        x_pred = F x
        P_pred = F P F^T + Q

    Returns new arrays; the inputs are not modified.
    """
    F = cv_transition_matrix(dt)
    Q = cv_process_noise(dt, q)
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def update(
    x: np.ndarray,
    P: np.ndarray,
    z: np.ndarray,
    z_pred: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
    angle_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Kalman (EKF) update with one measurement.

        y = z - z_pred                (innovation; wrap the angle if any)
        S = H P H^T + R               (innovation covariance)
        K = P H^T S^-1                (Kalman gain)
        x_new = x + K y
        P_new = (I - K H) P (I - K H)^T + K R K^T     (Joseph form)
        nis = y^T S^-1 y              (normalised innovation squared)

    Args:
        z_pred: h(x), the measurement the filter expects.
        H: Jacobian of h at x (for a linear sensor, just the H matrix).
        angle_index: index of an angle component in z (bearing), or None.

    Returns (x_new, P_new, nis). The inputs are not modified.
    """
    y = np.asarray(z, dtype=float) - z_pred
    if angle_index is not None:
        y[angle_index] = wrap_angle(y[angle_index])
    S = H @ P @ H.T + R
    S_inv = np.linalg.inv(S)
    K = P @ H.T @ S_inv
    x_new = x + K @ y
    I_KH = np.eye(len(x)) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    nis = float(y @ S_inv @ y)
    return x_new, P_new, nis


# ---------------------------------------------------------------------------
# Measurement Jacobians (provided)
# ---------------------------------------------------------------------------


def measurement_jacobian(model: str, x: np.ndarray, sensor_pos: np.ndarray) -> np.ndarray:
    """H = dh/dx at ``x``, shape (2, 4).

    position:       z = [px, py]                 -> H picks px and py.
    range_bearing:  z = [r, atan2(dy, dx)]       with dx = px - sx, dy = py - sy
        dr/dpx = dx / r        dr/dpy = dy / r
        db/dpx = -dy / r^2     db/dpy = dx / r^2
    Velocities do not enter either measurement, so their columns are zero.
    """
    H = np.zeros((2, STATE_DIM))
    if model == "position":
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        return H
    if model == "range_bearing":
        dx = x[0] - sensor_pos[0]
        dy = x[1] - sensor_pos[1]
        r2 = dx * dx + dy * dy
        if r2 < 1e-12:
            raise ValueError("target is on top of the sensor; bearing undefined")
        r = np.sqrt(r2)
        H[0, 0], H[0, 1] = dx / r, dy / r
        H[1, 0], H[1, 1] = -dy / r2, dx / r2
        return H
    raise ValueError(f"unknown measurement model {model!r}")


# ---------------------------------------------------------------------------
# C1: timestamp uncertainty as measurement noise (T06)
# ---------------------------------------------------------------------------


def timestamp_covariance(H: np.ndarray, x: np.ndarray, timestamp_std_ns: int) -> np.ndarray:
    """Extra measurement covariance caused by an uncertain timestamp (C1).

    If the true capture time is t + e with e ~ N(0, s^2), the target was
    really at x(t + e) ~ x(t) + e * dx/dt. Through the measurement function
    that shifts z by about e * J, with

        J = dh/dt = H @ dx/dt = H @ [vx, vy, 0, 0]        (constant velocity)

    so the measurement carries extra noise with covariance s^2 * J J^T.
    A fast target or a large timing error inflates R ALONG the direction of
    motion only, instead of everywhere (which is what +kappa does).

    First order (ignores the uncertainty of v itself). v0.1 has a static ego
    vehicle; with ego motion and rotation J gains extra terms (T08).
    """
    if timestamp_std_ns <= 0:
        return np.zeros((H.shape[0], H.shape[0]))
    s = ns_to_seconds(timestamp_std_ns)
    dxdt = np.array([x[2], x[3], 0.0, 0.0])
    J = H @ dxdt
    return s * s * np.outer(J, J)


# ---------------------------------------------------------------------------
# Baseline tracker B1 (provided)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensorSpec:
    """What the tracker knows about a sensor: its configuration, not truth."""

    model: str
    position: tuple[float, float]
    noise_std: tuple[float, ...]

    @property
    def R(self) -> np.ndarray:
        return np.diag(np.square(self.noise_std))


@dataclass
class TrackPoint:
    """The filter's belief right after one update.

    ``t_ns`` is the time the belief is ABOUT (the measurement's timestamp).
    ``available_ns`` is the time the belief EXISTS, i.e. when the fusion node
    could first use it. For B1 that is the arrival time; a buffering tracker
    produces it later. The difference is the staleness that T05 measures.
    """

    t_ns: int
    x: np.ndarray
    P: np.ndarray
    nis: float
    event_key: tuple[str, int]
    available_ns: int


@dataclass
class Track:
    target_id: int
    t_ns: int
    x: np.ndarray
    P: np.ndarray
    history: list[TrackPoint] = field(default_factory=list)


@dataclass
class B1Stats:
    updates: int = 0
    dropped_oosm: int = 0
    waiting_for_init: int = 0


class B1Tracker:
    """Baseline B1: one CV-EKF per target, arrival order, OOSMs dropped.

    Association is ORACLE: the caller passes the target id of each event,
    built from truth outside the tracker (the oracle helper module,
    ADR-0003). Reported results must say so.
    """

    oracle_association = True

    def __init__(
        self,
        sensors: Mapping[str, SensorSpec],
        q: float,
        init_velocity_std: float = 10.0,
        timestamp_cov: bool = False,
        r_scale: float = 1.0,
        adaptive_r: bool = False,
        adapt_rate: float = 0.05,
        adapt_sensor_noise_only: bool = False,
        isolate_timing: bool = False,
        clock_options: Mapping[str, float] | None = None,
    ) -> None:
        """
        Args:
            timestamp_cov: C1 (T06). Widen R by the event's DECLARED timestamp
                uncertainty, see :func:`timestamp_covariance`.
            r_scale: Baseline "+kappa": multiply every R by a constant. The
                usual engineering fix ("just inflate the noise"), which C1
                must beat to be worth anything.
            adaptive_r: Baseline B2 (T07). Learn a noise multiplier per sensor
                from its innovations, see :meth:`_adapt`.
            adapt_rate: How fast B2 follows changes (0..1, per update).
            adapt_sensor_noise_only: Audit A8. If False (v0.1 default), B2's
                multiplier k scales the WHOLE R, including the timing parts
                from C1 and C5: R = k (R_sensor + R_timing). If True, k scales
                only the sensor's own noise and the timing parts are added
                unscaled: R = k R_sensor + R_timing. Then "the sensor got
                noisier" and "its time stamp is uncertain" stay two separate
                numbers.
            isolate_timing: C5 (T10). Estimate each sensor's clock offset
                from its innovations (:class:`ClockIsolator`). Once a sensor
                is flagged, its measurements are shifted back by the
                estimated offset before the update, and B2 only sees what is
                left: real noise.
            clock_options: Keyword arguments for :class:`ClockIsolator`.
        """
        if q < 0:
            raise ValueError("q must be >= 0")
        if r_scale <= 0:
            raise ValueError("r_scale must be > 0")
        self.sensors = dict(sensors)
        self.q = q
        self.init_velocity_std = init_velocity_std
        if not 0 < adapt_rate <= 1:
            raise ValueError("adapt_rate must be in (0, 1]")
        self.timestamp_cov = timestamp_cov
        self.r_scale = r_scale
        self.adaptive_r = adaptive_r
        self.adapt_rate = adapt_rate
        self.adapt_sensor_noise_only = adapt_sensor_noise_only
        #: B2's current noise multiplier per sensor (1 = datasheet value).
        self.noise_scale: dict[str, float] = {sid: 1.0 for sid in self.sensors}
        #: (time_ns, sensor_id, multiplier) after every B2 step, for plots.
        self.noise_scale_log: list[tuple[int, str, float]] = []
        self.isolate_timing = isolate_timing
        #: C5's clock-offset estimates.
        self.clock = ClockIsolator(tuple(self.sensors), **(clock_options or {}))
        #: (time_ns, sensor_id, delta_s, std_s, flagged) after every C5 step.
        self.clock_log: list[tuple[int, str, float, float, bool]] = []
        self.tracks: dict[int, Track] = {}
        self.stats = B1Stats()

    def process(self, event: MeasurementEvent, target_id: int, now_ns: int | None = None) -> None:
        """Use one event for target ``target_id``.

        The target id comes from an association step outside the tracker
        (in simulation: the oracle association helper), never
        from a truth record. ``now_ns`` is the fusion node's clock when the
        event is processed; it defaults to the event's arrival time.
        """
        if not isinstance(event, MeasurementEvent):
            raise TypeError("the tracker accepts MeasurementEvent only")
        if not isinstance(target_id, Integral):
            raise TypeError("pass a target id (int), not a truth record (ADR-0003)")
        spec = self.sensors[event.sensor_id]
        tid = int(target_id)
        track = self.tracks.get(tid)

        if track is None:
            # Start a track from the first position measurement: we know
            # where the target is, but not how fast it moves.
            if spec.model != "position":
                self.stats.waiting_for_init += 1
                return
            P0 = np.diag([*np.square(spec.noise_std), *[self.init_velocity_std**2] * 2])
            self.tracks[tid] = Track(tid, event.capture_time_ns, np.array([*event.z, 0.0, 0.0]), P0)
            return

        if event.capture_time_ns < track.t_ns:
            self.stats.dropped_oosm += 1
            return

        dt = ns_to_seconds(event.capture_time_ns - track.t_ns)
        x, P = predict(track.x, track.P, dt, self.q)
        sensor_pos = np.asarray(spec.position, dtype=float)
        z_pred = measure(spec.model, x, sensor_pos)
        H = measurement_jacobian(spec.model, x, sensor_pos)
        angle = 1 if spec.model == "range_bearing" else None
        R_sensor = self.r_scale * spec.R
        R_model = R_sensor
        if self.timestamp_cov:
            R_model = R_model + timestamp_covariance(H, x, event.timestamp_std_ns)
        z = event.z_array
        if self.isolate_timing:
            z, R_model = self._isolate(event, x, P, z_pred, H, R_model, angle, R_sensor)
        R = self._scaled_R(event.sensor_id, R_model, R_sensor)
        if self.adaptive_r:
            self._adapt(event, z, x, P, z_pred, H, R_model, angle, R_sensor)
        x, P, nis = update(x, P, z, z_pred, H, R, angle_index=angle)

        track.x, track.P, track.t_ns = x, P, event.capture_time_ns
        available = event.arrival_time_ns if now_ns is None else now_ns
        track.history.append(TrackPoint(event.capture_time_ns, x, P, nis, event.key, available))
        self.stats.updates += 1

    def _isolate(
        self,
        event: MeasurementEvent,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
        z_pred: np.ndarray,
        H: np.ndarray,
        R_model: np.ndarray,
        angle: int | None,
        R_sensor: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """C5: estimate this sensor's clock offset and, if flagged, undo it.

        The decision uses the estimate from BEFORE this measurement, then the
        measurement is added to the estimate (same rule as B2). Correction:
        z + J * delta moves the measurement to where the target was at the
        stamped time; R grows by std(delta)^2 J J^T because delta is itself
        only an estimate (the same idea as C1).
        """
        sid = event.sensor_id
        J = timing_direction(H, x_pred)
        z = event.z_array
        if self.clock.clock_fault(sid):
            delta, std = self.clock.offset(sid)
            z = z + J * delta
            R_model = R_model + std**2 * np.outer(J, J)
        y = event.z_array - z_pred
        if angle is not None:
            y[angle] = wrap_angle(y[angle])
        R_used = self._scaled_R(sid, R_model, R_sensor)
        self.clock.update(sid, y, J, H @ P_pred @ H.T + R_used)
        delta, std = self.clock.offset(sid)
        self.clock_log.append((event.capture_time_ns, sid, delta, std, self.clock.clock_fault(sid)))
        return z, R_model

    def _scaled_R(self, sid: str, R_model: np.ndarray, R_sensor: np.ndarray | None) -> np.ndarray:
        """The R the update uses: B2's multiplier applied as configured."""
        if not self.adaptive_r:
            return R_model
        k = self.noise_scale[sid]
        if self.adapt_sensor_noise_only and R_sensor is not None:
            return k * R_sensor + (R_model - R_sensor)
        return k * R_model

    def _adapt(
        self,
        event: MeasurementEvent,
        z: np.ndarray,
        x_pred: np.ndarray,
        P_pred: np.ndarray,
        z_pred: np.ndarray,
        H: np.ndarray,
        R_model: np.ndarray,
        angle: int | None,
        R_sensor: np.ndarray | None = None,
    ) -> None:
        """B2: innovation-based noise estimate (Mehra 1970 style).

        If the sensor's real noise is ``k * R_model``, the innovation
        y = z - h(x_pred) has E[y y^T] = H P H^T + k R_model, so

            k ~ (y^T R_model^-1 y - trace(R_model^-1 H P H^T)) / m

        One sample is very noisy, so k is smoothed with an exponential moving
        average and kept in [1, 100]. The multiplier is used from the NEXT
        update on (this one already used the old value), so the estimate
        never depends on the measurement it is applied to.

        Known weakness, on purpose: B2 cannot tell WHY innovations are large.
        A wrong clock also makes them large, and B2 will then wrongly call
        the sensor noisy. Separating the two is hypothesis H5: with
        ``isolate_timing`` (C5, T10), ``z`` arrives here already corrected
        for an estimated clock offset, so B2 only sees what is left.
        """
        y = z - z_pred
        if angle is not None:
            y[angle] = wrap_angle(y[angle])
        S_known = H @ P_pred @ H.T
        R_scaled = R_model
        if self.adapt_sensor_noise_only and R_sensor is not None:
            # A8: E[y y^T] = H P H^T + R_timing + k R_sensor, so the timing
            # part is "known" like H P H^T and only R_sensor is scaled.
            S_known = S_known + (R_model - R_sensor)
            R_scaled = R_sensor
        R_inv = np.linalg.inv(R_scaled)
        sample = (y @ R_inv @ y - np.trace(R_inv @ S_known)) / len(y)
        old = self.noise_scale[event.sensor_id]
        new = (1 - self.adapt_rate) * old + self.adapt_rate * sample
        new = float(min(max(new, 1.0), 100.0))
        self.noise_scale[event.sensor_id] = new
        self.noise_scale_log.append((event.capture_time_ns, event.sensor_id, new))

    def run(
        self, events: Iterable[MeasurementEvent], association: Mapping[tuple[str, int], int]
    ) -> B1Tracker:
        """Process events in arrival order; ``association`` maps event key -> target id."""
        for e in events:
            self.process(e, association[e.key])
        return self


def sensor_specs_from_config(sensors: Iterable[object]) -> dict[str, SensorSpec]:
    """Build tracker sensor specs from simulator ``SensorConfig`` objects.

    Only the declared configuration is copied (model, mounting position,
    datasheet noise). Faults and true values stay in the simulator.
    """
    return {
        s.sensor_id: SensorSpec(s.model, tuple(s.position), tuple(s.noise_std))  # type: ignore[attr-defined]
        for s in sensors
    }
