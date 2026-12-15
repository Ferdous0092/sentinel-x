"""Scoring a tracker against ground truth (evaluation only, ADR-0003).

This module may read truth. Tracker code must never import it.

Two numbers matter for every filter:

* RMSE of position: how far off the estimate is, in metres.
* NEES (normalised estimation error squared): e^T P^-1 e, with e the state
  error. If the filter's covariance P is honest, the mean NEES over many
  steps is close to the state dimension (4). Much larger means the filter is
  overconfident, much smaller means it is too cautious.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sentinel_x.ekf import Track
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
