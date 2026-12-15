"""Tests for baseline B2, innovation-adaptive measurement noise (T07)."""

import numpy as np
import pytest

from sentinel_x.ekf import B1Tracker, sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import NoiseDegradationFault, default_scenario, simulate
from sentinel_x.sim.scenario import with_timestamp_jitter

Q = 0.2
LAG = 150_000_000


def _run(faults=(), **options):
    result = simulate(default_scenario(seed=4, duration=12.0, faults=faults))
    events, truth = from_simulation(result)
    tracker = FixedLagTracker(
        sensor_specs_from_config(result.config.sensors), Q, LAG, **options
    ).run(events, oracle_association(truth))
    grid = [seconds_to_ns(t) for t in np.arange(1.0, 12.0, 0.01)]
    scores = [
        score_current_time(tracker.tracks[i], result.truth[i], Q, grid) for i in tracker.tracks
    ]
    return tracker.inner, float(np.mean([s.pos_rmse for s in scores]))


def _mean_scale(inner, sensor, t0, t1):
    vals = [k for t, s, k in inner.noise_scale_log if s == sensor and t0 <= t / 1e9 < t1]
    return float(np.mean(vals))


def test_b2_learns_a_noisier_camera():
    fault = NoiseDegradationFault("camera", 4.0, 10.0, noise_scale=4.0)
    inner, _ = _run((fault,), adaptive_r=True)
    # noise std x4 -> variance x16; B2 should land in that region, and only for the camera
    assert 8 < _mean_scale(inner, "camera", 6.0, 10.0) < 30
    assert _mean_scale(inner, "radar", 6.0, 10.0) < 2
    assert _mean_scale(inner, "camera", 1.0, 4.0) < 2  # before the fault


def test_b2_recovers_after_the_fault():
    fault = NoiseDegradationFault("camera", 2.0, 6.0, noise_scale=4.0)
    inner, _ = _run((fault,), adaptive_r=True)
    assert _mean_scale(inner, "camera", 10.0, 12.0) < 2


def test_b2_helps_under_noise_and_costs_little_when_clean():
    fault = NoiseDegradationFault("camera", 3.0, 11.0, noise_scale=4.0)
    _, b3_noisy = _run((fault,))
    _, b2_noisy = _run((fault,), adaptive_r=True)
    _, b3_clean = _run()
    _, b2_clean = _run(adaptive_r=True)
    assert b2_noisy < 0.9 * b3_noisy
    assert b2_clean < 1.05 * b3_clean


def test_without_b2_the_multiplier_stays_one():
    inner, _ = _run((NoiseDegradationFault("camera", 2.0, 6.0, noise_scale=4.0),))
    assert set(inner.noise_scale.values()) == {1.0}
    assert inner.noise_scale_log == []


@pytest.mark.parametrize("rate", [0.0, -0.1, 1.5])
def test_adapt_rate_is_validated(rate):
    with pytest.raises(ValueError):
        B1Tracker({}, Q, adaptive_r=True, adapt_rate=rate)


# --- Audit A8: B2 scales the sensor noise only, not the timing part -------------


def _jitter_run(faults, **options):
    config = with_timestamp_jitter(
        default_scenario(seed=1, duration=12.0, faults=faults), 0.03, speed_factor=3.0
    )
    result = simulate(config)
    events, truth = from_simulation(result)
    specs = sensor_specs_from_config(result.config.sensors)
    tracker = FixedLagTracker(specs, 1.0, LAG, timestamp_cov=True, adaptive_r=True, **options)
    return tracker.run(events, oracle_association(truth)).inner


def test_separated_b2_finds_the_true_noise_increase():
    # camera noise std x4 = variance x16. Mixing C1's timing term into the
    # scaled R dilutes the estimate; scaling R_sensor only should not.
    fault = NoiseDegradationFault("camera", 4.0, 10.0, noise_scale=4.0)
    mixed = _mean_scale(_jitter_run((fault,)), "camera", 6.0, 10.0)
    inner = _jitter_run((fault,), adapt_sensor_noise_only=True)
    separated = _mean_scale(inner, "camera", 6.0, 10.0)
    assert abs(separated - 16.0) < abs(mixed - 16.0)
    assert 12 < separated < 22


def test_separation_changes_nothing_without_timing_terms():
    fault = NoiseDegradationFault("camera", 2.0, 6.0, noise_scale=4.0)
    a, rmse_a = _run((fault,), adaptive_r=True)
    b, rmse_b = _run((fault,), adaptive_r=True, adapt_sensor_noise_only=True)
    assert rmse_a == rmse_b
    assert a.noise_scale_log == b.noise_scale_log


def test_scaled_r_formula():
    specs = sensor_specs_from_config(default_scenario(seed=1).sensors)
    sid = next(iter(specs))
    R_sensor = np.diag([1.0, 2.0])
    R_model = R_sensor + np.diag([0.5, 0.5])  # sensor part + timing part
    for separated, expected in ((False, 3 * R_model), (True, 3 * R_sensor + np.diag([0.5, 0.5]))):
        tracker = B1Tracker(specs, 0.2, adaptive_r=True, adapt_sensor_noise_only=separated)
        tracker.noise_scale[sid] = 3.0
        np.testing.assert_allclose(tracker._scaled_R(sid, R_model, R_sensor), expected)
