"""Oracle association: the ONE place where ground truth meets the trackers (A1).

The v0.1 trackers (B1, B3 and their options) are single-target filters per
car; they need to be told which car an event belongs to. In simulation that
answer comes from the truth records. This module turns truth into a plain
mapping ``(sensor_id, sequence_id) -> target id`` OUTSIDE the trackers, so
no tracker module ever sees a :class:`TruthRecord` (ADR-0003). The
multi-target tracker of T13 (:mod:`sentinel_x.mot`) needs no oracle at all.

Any result that uses this module must say "oracle association".
"""

from __future__ import annotations

from collections.abc import Mapping

from sentinel_x.events import TruthRecord


def oracle_association(truth: Mapping[tuple[str, int], TruthRecord]) -> dict[tuple[str, int], int]:
    """Event key -> true target id, taken from the truth records."""
    return {key: int(record.target_id) for key, record in truth.items()}
