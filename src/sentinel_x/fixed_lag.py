"""Baseline B3: a fixed-lag reordering buffer in front of the EKF (T05).

Problem: messages arrive out of order (a slow camera next to a fast radar).
B1 throws a message away when its timestamp is older than the filter's
current time. In the default scenario that is about two thirds of the data.

B3's idea: wait. Every message is held for ``lag`` after it arrives. When the
fusion clock passes ``capture time + lag``, the message is released, and
released messages go to the filter in TIMESTAMP order. Any message whose
latency is below ``lag`` is therefore used in the right order.

The price is staleness: the filter's newest belief is always about ``lag``
old. To report where a target is NOW, the belief is predicted forward
(:func:`sentinel_x.evaluation.score_current_time`). Picking ``lag`` is the
trade-off between using more data and acting on older information.

This is a standard, well-known technique (Bar-Shalom et al.; Autoware's
object-merger uses the same idea). It is a baseline, not a contribution.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping

from sentinel_x.ekf import B1Tracker, SensorSpec
from sentinel_x.events import MeasurementEvent


class FixedLagTracker:
    """B3 = reorder buffer of ``lag_ns`` + the B1 filter behind it."""

    oracle_association = True

    def __init__(
        self, sensors: Mapping[str, SensorSpec], q: float, lag_ns: int, **filter_options: object
    ) -> None:
        """``filter_options`` go to the inner :class:`B1Tracker`
        (e.g. ``timestamp_cov=True`` for C1, ``r_scale=`` for +kappa)."""
        if lag_ns < 0:
            raise ValueError("lag_ns must be >= 0")
        self.lag_ns = lag_ns
        self.inner = B1Tracker(sensors, q, **filter_options)  # type: ignore[arg-type]
        # Heap entries: (capture_time_ns, sensor_id, sequence_id, event, target id).
        # sensor_id and sequence_id make the order exact when timestamps tie.
        self._heap: list[tuple[int, str, int, MeasurementEvent, int]] = []
        self.max_buffered = 0

    @property
    def tracks(self):
        return self.inner.tracks

    @property
    def stats(self):
        return self.inner.stats

    def _release_until(self, cutoff_ns: int, now_ns: int) -> None:
        while self._heap and self._heap[0][0] <= cutoff_ns:
            _, _, _, event, target_id = heapq.heappop(self._heap)
            self.inner.process(event, target_id, now_ns=now_ns)

    def process(self, event: MeasurementEvent, target_id: int) -> None:
        if not isinstance(event, MeasurementEvent):
            raise TypeError("the tracker accepts MeasurementEvent only")
        now = event.arrival_time_ns
        heapq.heappush(
            self._heap,
            (event.capture_time_ns, event.sensor_id, event.sequence_id, event, int(target_id)),
        )
        self.max_buffered = max(self.max_buffered, len(self._heap))
        self._release_until(now - self.lag_ns, now)

    def flush(self) -> None:
        """Release everything still buffered (end of a recording)."""
        if self._heap:
            last = max(entry[3].arrival_time_ns for entry in self._heap)
            self._release_until(2**62, last + self.lag_ns)

    def run(
        self, events: Iterable[MeasurementEvent], association: Mapping[tuple[str, int], int]
    ) -> FixedLagTracker:
        """``association`` maps event key -> target id (built outside the tracker)."""
        for e in events:
            self.process(e, association[e.key])
        self.flush()
        return self
