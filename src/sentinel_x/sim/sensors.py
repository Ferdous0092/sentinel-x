"""Sensor configuration and the measurements sensors produce.

Every measurement carries three different times. Keeping them apart is the
whole point of this project:

    true_time   when the sensor actually captured the data (physics).
                Hidden from the tracker; only evaluation may use it.
    t_stamp     the time the sensor *says* it captured the data. Equals
                true_time + clock error + timestamp jitter.
    t_arrival   when the fusion node receives the message, on the fusion
                node's own (correct) clock: true_time + latency.

A measurement is "out of sequence" (OOSM) when it arrives after a message with
a newer timestamp has already been processed. That happens naturally when
sensors have different latencies (e.g. a slow camera pipeline next to a fast
radar).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sentinel_x.measurement_models import (
    MEASUREMENT_DIM,
    MeasurementModel,
    measure,
    wrap_angle,
)
from sentinel_x.sim.faults import ClockOffsetFault, Fault, NoiseDegradationFault
from sentinel_x.sim.trajectory import Trajectory


@dataclass(frozen=True)
class SensorConfig:
    """Static description of one sensor.

    Attributes:
        sensor_id: Unique name, e.g. ``"radar"``.
        model: ``"position"`` or ``"range_bearing"``
            (see :mod:`sentinel_x.measurement_models`).
        rate_hz: Capture rate. The sensor captures at ``phase + k / rate_hz``.
        noise_std: Nominal 1-sigma noise per measurement component, e.g.
            (0.3 m, 0.01 rad) for range/bearing. This is the value a filter
            would read from the datasheet.
        position: Mounting position (x, y) in the world frame, in metres.
        phase: Time of the first capture (s). Different phases stop all
            sensors from firing at the same instant, like real hardware.
        latency_min: Fixed part of the delay from capture to arrival (s):
            exposure, readout, detector inference, bus transfer.
        latency_jitter: Mean of the *random* extra delay (s), drawn from an
            exponential distribution. Exponential because queueing and
            scheduling delays are one-sided: a message can be late, never
            earlier than physically possible. No clipping needed.
        timestamp_jitter_std: 1-sigma noise on the reported timestamp (s), with
            zero mean. This is the timestamp uncertainty that contribution C1
            models as extra covariance.
        drop_prob: Probability that a measurement is lost entirely.
    """

    sensor_id: str
    model: MeasurementModel
    rate_hz: float
    noise_std: tuple[float, ...]
    position: tuple[float, float] = (0.0, 0.0)
    phase: float = 0.0
    latency_min: float = 0.0
    latency_jitter: float = 0.0
    timestamp_jitter_std: float = 0.0
    drop_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.model not in MEASUREMENT_DIM:
            raise ValueError(f"unknown measurement model {self.model!r}")
        if len(self.noise_std) != MEASUREMENT_DIM[self.model]:
            raise ValueError(
                f"noise_std needs {MEASUREMENT_DIM[self.model]} entries for {self.model!r}"
            )
        if self.rate_hz <= 0:
            raise ValueError("rate_hz must be > 0")
        if any(s < 0 for s in self.noise_std):
            raise ValueError("noise_std entries must be >= 0")
        if min(self.phase, self.latency_min, self.latency_jitter, self.timestamp_jitter_std) < 0:
            raise ValueError("phase, latencies and timestamp jitter must be >= 0")
        if not 0.0 <= self.drop_prob < 1.0:
            raise ValueError("drop_prob must be in [0, 1)")

    @property
    def nominal_covariance(self) -> np.ndarray:
        """Nominal measurement covariance R = diag(noise_std^2), as a filter
        would configure it."""
        return np.diag(np.square(self.noise_std))

    def capture_times(self, duration: float) -> np.ndarray:
        """True capture times in [0, duration], rounded to 1 ns.

        Computed as ``phase + k / rate`` rather than by repeatedly adding the
        period, so floating-point error does not accumulate over long runs.
        """
        n = int(np.floor((duration - self.phase) * self.rate_hz + 1e-9)) + 1
        if n <= 0:
            return np.empty(0)
        t = self.phase + np.arange(n) / self.rate_hz
        return np.round(t, 9)


@dataclass(frozen=True, eq=False)
class Measurement:
    """One message as received by the fusion node.

    Fields a tracker may use: ``sensor_id``, ``target_id``, ``model``, ``z``,
    ``t_stamp``, ``t_arrival``.

    Fields prefixed ``true_`` are ground truth for evaluation and tests only.
    A tracker that reads them is cheating.
    """

    sensor_id: str
    target_id: int
    model: MeasurementModel
    z: np.ndarray
    t_stamp: float
    t_arrival: float
    true_time: float
    true_clock_offset: float
    true_noise_scale: float

    @property
    def latency(self) -> float:
        """True capture-to-arrival delay (ground truth)."""
        return self.t_arrival - self.true_time


def _clock_offset(faults: Sequence[Fault], sensor_id: str, t: float) -> float:
    return sum(
        f.offset_at(t)
        for f in faults
        if isinstance(f, ClockOffsetFault) and f.sensor_id == sensor_id
    )


def _noise_scale(faults: Sequence[Fault], sensor_id: str, t: float) -> float:
    scale = 1.0
    for f in faults:
        if isinstance(f, NoiseDegradationFault) and f.sensor_id == sensor_id:
            scale *= f.scale_at(t)
    return scale


def generate_measurements(
    sensor: SensorConfig,
    trajectory: Trajectory,
    capture_times: np.ndarray,
    faults: Sequence[Fault],
    rng: np.random.Generator,
) -> list[Measurement]:
    """All measurements of one target by one sensor.

    For each capture time, in this order:
      1. maybe drop the measurement (``drop_prob``);
      2. z = h(true state at true time) + noise * fault noise scale;
      3. t_stamp = true time + clock fault offset + timestamp jitter;
      4. t_arrival = true time + latency_min + Exponential(latency_jitter).

    The random draws happen for every capture time even when a value is not
    used (e.g. after a drop), so changing ``drop_prob`` does not reshuffle the
    noise of all later measurements. That keeps A/B comparisons fair.
    """
    sensor_pos = np.asarray(sensor.position, dtype=float)
    std = np.asarray(sensor.noise_std, dtype=float)
    out: list[Measurement] = []
    for t in capture_times:
        dropped = rng.random() < sensor.drop_prob
        unit_noise = rng.standard_normal(len(std))
        ts_jitter = rng.normal(0.0, sensor.timestamp_jitter_std)
        extra_delay = rng.exponential(sensor.latency_jitter) if sensor.latency_jitter > 0 else 0.0
        if dropped:
            continue

        scale = _noise_scale(faults, sensor.sensor_id, t)
        z = measure(sensor.model, trajectory.state_at(t), sensor_pos) + scale * std * unit_noise
        if sensor.model == "range_bearing":
            z[1] = wrap_angle(z[1])

        offset = _clock_offset(faults, sensor.sensor_id, t)
        t_stamp = round(t + offset + ts_jitter, 9)
        t_arrival = round(t + sensor.latency_min + extra_delay, 9)

        out.append(
            Measurement(
                sensor_id=sensor.sensor_id,
                target_id=trajectory.target_id,
                model=sensor.model,
                z=z,
                t_stamp=t_stamp,
                t_arrival=t_arrival,
                true_time=float(t),
                true_clock_offset=offset,
                true_noise_scale=scale,
            )
        )
    return out
