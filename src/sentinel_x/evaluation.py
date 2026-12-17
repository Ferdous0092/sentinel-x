"""Scoring a tracker against ground truth (evaluation only, ADR-0003).

This module may read truth. Tracker code must never import it.

Two numbers matter for every filter:

* RMSE of position: how far off the estimate is, in metres.
* NEES (normalised estimation error squared): e^T P^-1 e, with e the state
  error. If the filter's covariance P matches its real error, the mean
  NEES over many steps is close to the state dimension (4). Much larger
  means the filter is overconfident, much smaller means it is too cautious.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sentinel_x.ekf import Track, predict
from sentinel_x.events import TruthRecord, ns_to_seconds


@dataclass(frozen=True)
class TrackScore:
    target_id: int
    n: int
    pos_rmse: float
    vel_rmse: float
    mean_nees: float
    mean_nis: float


def score_track(
    track: Track,
    trajectory: object,
    truth: Mapping[tuple[str, int], TruthRecord],
    skip_first: int = 10,
) -> TrackScore:
    """Compare each filter update with the true state at the TRUE capture time.

    The first ``skip_first`` updates are skipped: right after initialisation
    the velocity is still unknown and would dominate the averages.
    """
    points = track.history[skip_first:]
    if not points:
        raise ValueError(f"track {track.target_id} has no updates after skip_first")
    pos_sq, vel_sq, nees, nis = [], [], [], []
    for p in points:
        t_true = ns_to_seconds(truth[p.event_key].true_capture_time_ns)
        err = p.x - trajectory.state_at(t_true)  # type: ignore[attr-defined]
        pos_sq.append(err[0] ** 2 + err[1] ** 2)
        vel_sq.append(err[2] ** 2 + err[3] ** 2)
        nees.append(float(err @ np.linalg.solve(p.P, err)))
        nis.append(p.nis)
    return TrackScore(
        target_id=track.target_id,
        n=len(points),
        pos_rmse=float(np.sqrt(np.mean(pos_sq))),
        vel_rmse=float(np.sqrt(np.mean(vel_sq))),
        mean_nees=float(np.mean(nees)),
        mean_nis=float(np.mean(nis)),
    )


@dataclass(frozen=True)
class CurrentTimeScore:
    """Accuracy of "where is the target NOW", the number that matters for a
    vehicle that has to act. See :func:`score_current_time`."""

    target_id: int
    n: int
    pos_rmse: float
    mean_nees: float
    mean_staleness_ms: float


def score_current_time(
    track: Track,
    trajectory: object,
    q: float,
    eval_times_ns: Sequence[int],
) -> CurrentTimeScore:
    """At each evaluation instant t, take the newest belief that EXISTS at t
    (``available_ns <= t``), predict it forward to t, and compare with the
    truth at t.

    This is the fair way to compare trackers that buffer (B3) with trackers
    that do not (B1): a buffered estimate is better about the past but older,
    and predicting it to "now" charges it for that age.
    Instants before the first available belief are skipped.
    """
    points = sorted(track.history, key=lambda p: p.available_ns)
    avail = [p.available_ns for p in points]
    pos_sq, nees, stale = [], [], []
    for t in eval_times_ns:
        i = bisect.bisect_right(avail, t) - 1
        if i < 0:
            continue
        # Several beliefs can become available at the same instant (a buffer
        # releasing a batch); the last one released is the newest.
        p = points[i]
        dt = ns_to_seconds(t - p.t_ns)
        x, P = predict(p.x, p.P, dt, q)
        err = x - trajectory.state_at(ns_to_seconds(t))  # type: ignore[attr-defined]
        pos_sq.append(err[0] ** 2 + err[1] ** 2)
        nees.append(float(err @ np.linalg.solve(P, err)))
        stale.append((t - p.t_ns) / 1e6)
    if not pos_sq:
        raise ValueError(f"track {track.target_id}: no belief available at any eval time")
    return CurrentTimeScore(
        target_id=track.target_id,
        n=len(pos_sq),
        pos_rmse=float(np.sqrt(np.mean(pos_sq))),
        mean_nees=float(np.mean(nees)),
        mean_staleness_ms=float(np.mean(stale)),
    )
