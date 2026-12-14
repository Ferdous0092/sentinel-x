"""Fault injection: wrong clocks and degraded sensors.

These two faults are the heart of contribution C5. Both make a sensor's
measurements disagree with the filter's prediction, so a naive filter cannot
tell them apart. Physically they are different:

* **Clock offset** (timing fault): the measurement itself is perfect, but it
  is stamped with the wrong time. The filter compares it with the prediction
  for the wrong instant, so the error it sees is about ``velocity * offset``.
  It *grows with target speed* and points along the direction of motion.

* **Noise degradation** (sensor fault: rain, dirt, interference): the
  timestamp is right but the measurement is noisier. The error it causes
  does *not* depend on target speed.

C5 later exploits exactly this difference (innovation vs. velocity). The
simulator only has to inject the faults faithfully.

Fault windows are evaluated on the *true* capture time, because a fault
happens in physical time regardless of what the faulty clock says. If two
faults of the same kind overlap on one sensor, offsets add and noise scales
multiply.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ClockOffsetFault:
    """The sensor's clock is wrong between ``t_start`` and ``t_end``.

    Reported timestamp = true time + ``offset_at(true time)``.

    Attributes:
        sensor_id: Which sensor is affected.
        t_start: Start of the fault (s, true time, inclusive).
        t_end: End of the fault (s, true time, exclusive). ``inf`` = never ends.
        offset: Step offset in seconds. Positive means the sensor claims the
            measurement happened *later* than it did.
        drift_rate: Additional drift in s/s (e.g. 1e-3 = 1 ms of extra error
            per second), modelling a clock that loses sync gradually, such as
            after a PTP/gPTP outage.
    """

    sensor_id: str
    t_start: float
    t_end: float = math.inf
    offset: float = 0.0
    drift_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.t_end <= self.t_start:
            raise ValueError("t_end must be after t_start")

    def offset_at(self, t_true: float) -> float:
        """Clock error in seconds at true time ``t_true`` (0 outside the window)."""
        if self.t_start <= t_true < self.t_end:
            return self.offset + self.drift_rate * (t_true - self.t_start)
        return 0.0


@dataclass(frozen=True)
class NoiseDegradationFault:
    """The sensor's noise standard deviation is multiplied by ``noise_scale``
    between ``t_start`` and ``t_end``.

    The filter is *not* told about this, so its nominal noise model becomes
    over-confident during the window, which is the realistic case.
    """

    sensor_id: str
    t_start: float
    t_end: float = math.inf
    noise_scale: float = 3.0

    def __post_init__(self) -> None:
        if self.t_end <= self.t_start:
            raise ValueError("t_end must be after t_start")
        if self.noise_scale <= 0:
            raise ValueError("noise_scale must be > 0")

    def scale_at(self, t_true: float) -> float:
        """Noise multiplier at true time ``t_true`` (1 outside the window)."""
        if self.t_start <= t_true < self.t_end:
            return self.noise_scale
        return 1.0


Fault = ClockOffsetFault | NoiseDegradationFault
