"""The measurement event: what a tracker is allowed to see (ADR-0004).

Every sensor reading that crosses a module boundary (simulator -> tracker,
CARLA -> tracker, file -> tracker) is a :class:`MeasurementEvent`. Two rules:

1. Times are whole nanoseconds (``int``), never float seconds. Integers
   compare and sort exactly, give the same result in Python and C++, and
   match ROS 2 (``sec`` + ``nanosec``). A filter converts to float seconds
   once, inside its own maths.
2. Ground truth is NOT inside the event (ADR-0003). The simulator's hidden
   values (true capture time, clock offset, noise scale, which target was
   measured) go into a separate :class:`TruthRecord`, joined by
   ``(sensor_id, sequence_id)``. A tracker receives only events, so it
   cannot cheat by accident. Evaluation code gets both.

Events are saved as JSON Lines (one JSON object per line), so a run can be
replayed later bit for bit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sentinel_x.measurement_models import MEASUREMENT_DIM

NS_PER_S = 1_000_000_000
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
SCHEMA_VERSION = 1


def seconds_to_ns(t: float) -> int:
    """Float seconds -> integer nanoseconds, rounded to the nearest ns."""
    if not math.isfinite(t):
        raise ValueError(f"time must be finite, got {t!r}")
    return round(t * NS_PER_S)


def ns_to_seconds(t_ns: int) -> float:
    """Integer nanoseconds -> float seconds (for use inside a filter)."""
    return t_ns / NS_PER_S


def _check_int64(name: str, value: object) -> None:
    # bool is a subclass of int in Python, so exclude it explicitly.
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int (nanoseconds), got {type(value).__name__}")
    if not INT64_MIN <= value <= INT64_MAX:
        raise ValueError(f"{name}={value} does not fit in int64")


@dataclass(frozen=True)
class MeasurementEvent:
    """One measurement as the fusion node receives it.

    Attributes:
        sensor_id: Which sensor sent it, e.g. ``"radar"``.
        sequence_id: The sensor's own message counter (0, 1, 2, ...), like
            the sequence number in a ROS header. ``(sensor_id, sequence_id)``
            is unique and links the event to its :class:`TruthRecord`.
        model: Measurement model, ``"position"`` or ``"range_bearing"``.
        z: Measurement values, a tuple of floats (a tuple, not an array, so
            the event is immutable and compares exactly).
        capture_time_ns: When the sensor SAYS it captured the data, on the
            sensor's own clock. May be wrong (clock fault, jitter) and may
            even be negative near t = 0.
        arrival_time_ns: When the fusion node received it, on the fusion
            node's clock.
        timestamp_std_ns: The timestamp uncertainty the sensor's datasheet
            or configuration DECLARES (1 sigma). Never the value the fault
            injector actually used: C1 must cope with a wrong declaration.

    ``arrival_time_ns - capture_time_ns`` is the *apparent* latency. It is not
    checked to be positive: a sensor clock running ahead can make it negative,
    and detecting exactly that is part of the project.
    """

    sensor_id: str
    sequence_id: int
    model: str
    z: tuple[float, ...]
    capture_time_ns: int
    arrival_time_ns: int
    timestamp_std_ns: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_id, str) or not self.sensor_id:
            raise ValueError("sensor_id must be a non-empty string")
        _check_int64("sequence_id", self.sequence_id)
        if self.sequence_id < 0:
            raise ValueError("sequence_id must be >= 0")
        if self.model not in MEASUREMENT_DIM:
            raise ValueError(f"unknown measurement model {self.model!r}")
        if not isinstance(self.z, tuple):
            raise TypeError("z must be a tuple of floats (use MeasurementEvent.make for arrays)")
        if len(self.z) != MEASUREMENT_DIM[self.model]:
            raise ValueError(
                f"z has {len(self.z)} values, model {self.model!r} needs "
                f"{MEASUREMENT_DIM[self.model]}"
            )
        if not all(isinstance(v, float) and math.isfinite(v) for v in self.z):
            raise ValueError(f"z values must be finite floats, got {self.z!r}")
        _check_int64("capture_time_ns", self.capture_time_ns)
        _check_int64("arrival_time_ns", self.arrival_time_ns)
        _check_int64("timestamp_std_ns", self.timestamp_std_ns)
        if self.timestamp_std_ns < 0:
            raise ValueError("timestamp_std_ns must be >= 0")

    @classmethod
    def make(cls, *, z: Sequence[float] | np.ndarray, **fields: Any) -> MeasurementEvent:
        """Build an event from any sequence or numpy array of measurement values."""
        return cls(z=tuple(float(v) for v in np.asarray(z, dtype=float).ravel()), **fields)

    @property
    def z_array(self) -> np.ndarray:
        """The measurement as a fresh numpy array (safe to modify)."""
        return np.array(self.z, dtype=float)

    @property
    def apparent_latency_ns(self) -> int:
        """Arrival minus reported capture time. What a tracker can see."""
        return self.arrival_time_ns - self.capture_time_ns

    @property
    def key(self) -> tuple[str, int]:
        """``(sensor_id, sequence_id)``: the unique id of this message."""
        return (self.sensor_id, self.sequence_id)

    def order_key(self) -> tuple[int, str, int]:
        """Sort key for processing in arrival order, with exact tie-breaking."""
        return (self.arrival_time_ns, self.sensor_id, self.sequence_id)


@dataclass(frozen=True)
class TruthRecord:
    """Hidden ground truth for one event. Evaluation, tests and the explicitly
    labelled oracle-association mode only (ADR-0003)."""

    sensor_id: str
    sequence_id: int
    target_id: int
    true_capture_time_ns: int
    true_clock_offset_ns: int
    true_noise_scale: float


def from_simulation(
    result: Any,
) -> tuple[list[MeasurementEvent], dict[tuple[str, int], TruthRecord]]:
    """Convert a :class:`~sentinel_x.sim.SimulationResult` to events + truth.

    This is the ONE place where the simulator's float seconds become integer
    nanoseconds and where truth is split off (ADR-0003, ADR-0004).

    Returns the events in arrival order, and the truth records keyed by
    ``(sensor_id, sequence_id)``. Each sensor numbers its messages 0, 1, 2,
    ... in the order they arrive.
    """
    declared_std = {
        s.sensor_id: seconds_to_ns(s.timestamp_jitter_std) for s in result.config.sensors
    }
    counters: dict[str, int] = {}
    events: list[MeasurementEvent] = []
    truth: dict[tuple[str, int], TruthRecord] = {}
    for m in result.measurements:
        seq = counters.get(m.sensor_id, 0)
        counters[m.sensor_id] = seq + 1
        events.append(
            MeasurementEvent.make(
                sensor_id=m.sensor_id,
                sequence_id=seq,
                model=m.model,
                z=m.z,
                capture_time_ns=seconds_to_ns(m.t_stamp),
                arrival_time_ns=seconds_to_ns(m.t_arrival),
                timestamp_std_ns=declared_std[m.sensor_id],
            )
        )
        truth[(m.sensor_id, seq)] = TruthRecord(
            sensor_id=m.sensor_id,
            sequence_id=seq,
            target_id=int(m.target_id),
            true_capture_time_ns=seconds_to_ns(m.true_time),
            true_clock_offset_ns=seconds_to_ns(m.true_clock_offset),
            true_noise_scale=float(m.true_noise_scale),
        )
    return events, truth


def validate_stream(events: Sequence[MeasurementEvent]) -> None:
    """Check a whole stream: unique ``(sensor_id, sequence_id)`` and
    non-decreasing arrival time.

    Capture times are allowed to go backwards (that is what an out-of-sequence
    measurement is). Arrival times are not: the fusion node receives messages
    one after another.
    """
    seen: set[tuple[str, int]] = set()
    last_arrival: int | None = None
    for e in events:
        if e.key in seen:
            raise ValueError(f"duplicate message {e.key}")
        seen.add(e.key)
        if last_arrival is not None and e.arrival_time_ns < last_arrival:
            raise ValueError(
                f"message {e.key} arrives at {e.arrival_time_ns} ns, before the "
                f"previous event ({last_arrival} ns)"
            )
        last_arrival = e.arrival_time_ns


def write_jsonl(path: str | Path, events: Iterable[MeasurementEvent]) -> int:
    """Write events as JSON Lines with a header line. Returns the event count.

    Output is byte-for-byte deterministic: same events -> same file.
    Floats are written with Python's shortest exact repr, so they read back
    identical.
    """
    path = Path(path)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"schema": "sentinel_x.MeasurementEvent", "version": SCHEMA_VERSION}))
        f.write("\n")
        for e in events:
            f.write(json.dumps(asdict(e), sort_keys=True, allow_nan=False))
            f.write("\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[MeasurementEvent]:
    """Read events written by :func:`write_jsonl`. Every event is re-validated."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty file")
    header = json.loads(lines[0])
    if header.get("schema") != "sentinel_x.MeasurementEvent":
        raise ValueError(f"{path}: not a MeasurementEvent file")
    if header.get("version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema version {header.get('version')}, need {SCHEMA_VERSION}")
    events = []
    for n, line in enumerate(lines[1:], start=2):
        try:
            d = json.loads(line)
            d["z"] = tuple(float(v) for v in d["z"])
            events.append(MeasurementEvent(**d))
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{path}, line {n}: {exc}") from exc
    return events
