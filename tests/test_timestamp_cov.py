"""Tests for C1, timestamp uncertainty as measurement covariance (T06)."""

import numpy as np
import pytest

from sentinel_x.ekf import measurement_jacobian, sensor_specs_from_config, timestamp_covariance
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import default_scenario, simulate, with_timestamp_jitter

MS = 1_000_000
Q = 0.2


def test_covariance_points_along_the_motion():
    x = np.array([10.0, 0.0, 20.0, 0.0])  # moving along +x at 20 m/s
    H = measurement_jacobian("position", x, np.zeros(2))
    C = timestamp_covariance(H, x, 30 * MS)
    # 30 ms at 20 m/s = 0.6 m of position uncertainty, only along x
    np.testing.assert_allclose(C, [[0.36, 0.0], [0.0, 0.0]], atol=1e-12)


def test_covariance_is_zero_without_jitter_or_motion():
    H = measurement_jacobian("position", np.zeros(4), np.zeros(2))
    assert not timestamp_covariance(H, np.array([1.0, 2.0, 3.0, 4.0]), 0).any()
    assert not timestamp_covariance(H, np.array([1.0, 2.0, 0.0, 0.0]), 50 * MS).any()


def test_covariance_matches_a_finite_difference_of_the_measurement():
    # Range/bearing: shifting the capture time by e moves z by ~ e * J.
    from sentinel_x.measurement_models import measure

    x = np.array([30.0, 10.0, -8.0, 5.0])
    sensor = np.array([2.0, 0.0])
    H = measurement_jacobian("range_bearing", x, sensor)
    e = 1e-6
    x_later = x + e * np.array([x[2], x[3], 0.0, 0.0])
    J_numeric = (
        measure("range_bearing", x_later, sensor) - measure("range_bearing", x, sensor)
    ) / e
    C = timestamp_covariance(H, x, 1_000_000_000)  # s = 1 s -> C = J J^T
    np.testing.assert_allclose(C, np.outer(J_numeric, J_numeric), rtol=1e-5)


def _run(config, **options):
    result = simulate(config)
    events, truth = from_simulation(result)
    tracker = FixedLagTracker(
        sensor_specs_from_config(result.config.sensors), Q, 150 * MS, **options
    ).run(events, oracle_association(truth))
    grid = [seconds_to_ns(t) for t in np.arange(1.0, config.duration, 0.01)]
    scores = [
        score_current_time(tracker.tracks[i], result.truth[i], Q, grid) for i in tracker.tracks
    ]
    return (
        tracker,
        float(np.mean([s.pos_rmse for s in scores])),
        float(np.mean([s.mean_nees for s in scores])),
    )


def test_zero_jitter_c1_is_identical_to_b3():
    config = with_timestamp_jitter(default_scenario(seed=1, duration=6.0), 0.0)
    b3, *_ = _run(config)
    c1, *_ = _run(config, timestamp_cov=True)
    for tid in b3.tracks:
        for p, r in zip(b3.tracks[tid].history, c1.tracks[tid].history, strict=True):
            np.testing.assert_array_equal(p.x, r.x)


@pytest.mark.parametrize("seed", [1, 2])
def test_c1_beats_b3_and_kappa_under_large_jitter(seed):
    config = with_timestamp_jitter(
        default_scenario(seed=seed, duration=10.0), 0.05, speed_factor=3.0
    )
    _, b3_rmse, b3_nees = _run(config)
    _, k4_rmse, _ = _run(config, r_scale=4.0)
    _, c1_rmse, c1_nees = _run(config, timestamp_cov=True)
    assert c1_rmse < 0.9 * b3_rmse
    assert c1_rmse < k4_rmse
    assert b3_nees > 8  # plain B3 is overconfident...
    assert 2.5 < c1_nees < 6.5  # ...C1 keeps its uncertainty honest


def test_with_timestamp_jitter_changes_only_what_it_says():
    base = default_scenario(seed=0)
    cfg = with_timestamp_jitter(base, 0.02, speed_factor=2.0)
    assert all(s.timestamp_jitter_std == 0.02 for s in cfg.sensors)
    assert [s.noise_std for s in cfg.sensors] == [s.noise_std for s in base.sensors]
    assert cfg.targets[0].initial_state[2] == 2 * base.targets[0].initial_state[2]
    assert cfg.targets[0].initial_state[:2] == base.targets[0].initial_state[:2]
    with pytest.raises(ValueError):
        with_timestamp_jitter(base, -0.01)


def test_r_scale_must_be_positive():
    with pytest.raises(ValueError):
        FixedLagTracker({}, Q, 0, r_scale=0.0)
