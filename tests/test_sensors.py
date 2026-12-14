import numpy as np
import pytest

from sentinel_x.measurement_models import measure
from sentinel_x.sim import SensorConfig, TargetConfig, simulate


def test_capture_times_follow_rate_and_phase():
    s = SensorConfig("s", "position", rate_hz=4.0, noise_std=(0.1, 0.1), phase=0.1)
    np.testing.assert_allclose(s.capture_times(1.0), [0.1, 0.35, 0.6, 0.85])


def test_capture_times_do_not_drift_over_long_runs():
    s = SensorConfig("s", "position", rate_hz=30.0, noise_std=(0.1, 0.1))
    t = s.capture_times(3600.0)
    assert len(t) == 30 * 3600 + 1
    assert t[-1] == 3600.0  # exact, no accumulated float error


def test_noise_free_measurement_equals_truth_at_true_time(make_config):
    result = simulate(make_config())
    for m in result.measurements:
        expected = measure("position", result.truth[1].state_at(m.true_time), np.zeros(2))
        np.testing.assert_allclose(m.z, expected)


def test_without_timing_effects_all_times_agree(make_config):
    result = simulate(make_config())
    for m in result.measurements:
        assert m.t_stamp == m.true_time == m.t_arrival


def test_latency_is_at_least_minimum_and_has_expected_mean(make_config):
    cfg = make_config(duration=200.0, sensor={"latency_min": 0.05, "latency_jitter": 0.02})
    lat = np.array([m.latency for m in simulate(cfg).measurements])
    assert lat.min() >= 0.05 - 1e-9
    assert lat.mean() == pytest.approx(0.07, abs=0.002)


def test_timestamp_jitter_has_requested_std(make_config):
    cfg = make_config(duration=200.0, sensor={"timestamp_jitter_std": 0.003})
    err = np.array([m.t_stamp - m.true_time for m in simulate(cfg).measurements])
    assert err.mean() == pytest.approx(0.0, abs=3e-4)
    assert err.std() == pytest.approx(0.003, rel=0.05)


def test_measurement_noise_has_requested_std(make_config):
    cfg = make_config(duration=200.0, sensor={"noise_std": (0.2, 0.5)})
    result = simulate(cfg)
    resid = np.array([m.z - result.truth[1].state_at(m.true_time)[:2] for m in result.measurements])
    np.testing.assert_allclose(resid.std(axis=0), [0.2, 0.5], rtol=0.05)


def test_range_bearing_noise_and_wrapping(make_config):
    # Target sits just across the +-180 deg line, so noisy bearings straddle it.
    target = TargetConfig(1, (-50.0, 0.01, 0.0, 0.0), accel_noise_density=0.0)
    cfg = make_config(
        duration=100.0,
        target=target,
        sensor={"model": "range_bearing", "noise_std": (0.3, 0.02)},
    )
    z = np.array([m.z for m in simulate(cfg).measurements])
    assert np.all(np.abs(z[:, 1]) <= np.pi)
    assert np.any(z[:, 1] < 0) and np.any(z[:, 1] > 0)  # wrapped both ways
    # Bearing error measured on the circle, not by plain subtraction.
    bearing_err = np.angle(np.exp(1j * (z[:, 1] - np.arctan2(0.01, -50.0))))
    assert bearing_err.std() == pytest.approx(0.02, rel=0.1)
    assert z[:, 0].std() == pytest.approx(0.3, rel=0.1)


def test_drop_probability(make_config):
    cfg = make_config(duration=500.0, sensor={"drop_prob": 0.3})
    n_captured = len(cfg.sensors[0].capture_times(500.0))
    kept = len(simulate(cfg).measurements) / n_captured
    assert kept == pytest.approx(0.7, abs=0.02)


def test_nominal_covariance():
    s = SensorConfig("r", "range_bearing", rate_hz=1.0, noise_std=(0.5, 0.01))
    np.testing.assert_allclose(s.nominal_covariance, np.diag([0.25, 1e-4]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "sonar"},
        {"noise_std": (0.1,)},
        {"noise_std": (-0.1, 0.1)},
        {"rate_hz": 0.0},
        {"latency_min": -0.01},
        {"drop_prob": 1.0},
    ],
)
def test_sensor_config_validation(kwargs):
    base = {"sensor_id": "s", "model": "position", "rate_hz": 10.0, "noise_std": (0.1, 0.1)}
    with pytest.raises(ValueError):
        SensorConfig(**{**base, **kwargs})
