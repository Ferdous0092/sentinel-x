"""Tests for the fixed-lag buffer B3 and current-time scoring (T05)."""

import numpy as np
import pytest

from sentinel_x.ekf import B1Tracker, sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import default_scenario, simulate

MS = 1_000_000
Q = 0.2


@pytest.fixture(scope="module")
def scenario():
    result = simulate(default_scenario(seed=1, duration=8.0))
    events, truth = from_simulation(result)
    return result, events, truth, sensor_specs_from_config(result.config.sensors)


def _histories(tracker):
    return {tid: [(p.t_ns, p.x.tolist()) for p in tr.history] for tid, tr in tracker.tracks.items()}


def test_long_lag_equals_offline_chronological_processing(scenario):
    # With a lag longer than any latency, B3 must give EXACTLY the result of
    # processing all events sorted by timestamp, as if nothing were delayed.
    _, events, truth, specs = scenario
    b3 = FixedLagTracker(specs, Q, lag_ns=1000 * MS).run(events, oracle_association(truth))
    offline = B1Tracker(specs, Q)
    for e in sorted(events, key=lambda e: (e.capture_time_ns, e.sensor_id, e.sequence_id)):
        offline.process(e, truth[e.key].target_id)
    assert b3.stats.dropped_oosm == 0
    assert _histories(b3) == _histories(offline)


def test_zero_lag_behaves_like_b1(scenario):
    _, events, truth, specs = scenario
    b1 = B1Tracker(specs, Q).run(events, oracle_association(truth))
    b3 = FixedLagTracker(specs, Q, lag_ns=0).run(events, oracle_association(truth))
    assert _histories(b3) == _histories(b1)
    assert b3.stats.dropped_oosm == b1.stats.dropped_oosm


def test_lag_uses_more_data(scenario):
    _, events, truth, specs = scenario
    b1 = B1Tracker(specs, Q).run(events, oracle_association(truth))
    b3 = FixedLagTracker(specs, Q, lag_ns=100 * MS).run(events, oracle_association(truth))
    assert b3.stats.updates > 2 * b1.stats.updates
    assert b3.stats.dropped_oosm < 0.1 * len(events)
    assert b3.max_buffered > 0


def test_beliefs_become_available_only_after_the_lag(scenario):
    _, events, truth, specs = scenario
    b3 = FixedLagTracker(specs, Q, lag_ns=100 * MS).run(events, oracle_association(truth))
    for track in b3.tracks.values():
        for p in track.history:
            assert p.available_ns >= p.t_ns + 100 * MS


def test_moderate_lag_beats_b1_on_current_time_accuracy(scenario):
    result, events, truth, specs = scenario
    grid = [seconds_to_ns(t) for t in np.arange(1.0, 8.0, 0.01)]

    def now_rmse(tracker):
        scores = [
            score_current_time(tracker.tracks[i], result.truth[i], Q, grid) for i in (1, 2, 3)
        ]
        return float(np.mean([s.pos_rmse for s in scores])), scores

    b1_rmse, _ = now_rmse(B1Tracker(specs, Q).run(events, oracle_association(truth)))
    b3_rmse, b3_scores = now_rmse(
        FixedLagTracker(specs, Q, 75 * MS).run(events, oracle_association(truth))
    )
    assert b3_rmse < 0.85 * b1_rmse
    for s in b3_scores:
        assert s.mean_staleness_ms > 75  # it really is older...
        assert 2.5 < s.mean_nees < 6.0  # ...and its uncertainty stays honest


def test_negative_lag_is_rejected(scenario):
    *_, specs = scenario
    with pytest.raises(ValueError):
        FixedLagTracker(specs, Q, lag_ns=-1)
