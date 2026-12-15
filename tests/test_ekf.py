"""Tests for the CV-EKF (T04). predict() and update() are checked against
hand-computed numbers, the Jacobian against finite differences, and the whole
filter against a simulated scenario (consistency: NEES ~ 4, NIS ~ 2)."""

import numpy as np
import pytest

from sentinel_x.ekf import (
    B1Tracker,
    SensorSpec,
    measurement_jacobian,
    predict,
    sensor_specs_from_config,
    update,
)
from sentinel_x.evaluation import score_track
from sentinel_x.events import from_simulation
from sentinel_x.measurement_models import measure
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import default_scenario, simulate

H_POS = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

# --- predict ----------------------------------------------------------------


def test_predict_moves_position_by_velocity_times_dt():
    x, P = predict(np.array([0.0, 0.0, 1.0, 2.0]), np.eye(4), dt=0.5, q=0.0)
    np.testing.assert_allclose(x, [0.5, 1.0, 1.0, 2.0])
    # P = F P F^T with P = I: position variance 1 + dt^2, pos-vel covariance dt
    np.testing.assert_allclose(P[0, 0], 1.25)
    np.testing.assert_allclose(P[0, 2], 0.5)
    np.testing.assert_allclose(P[2, 2], 1.0)


def test_predict_adds_process_noise():
    _, P0 = predict(np.zeros(4), np.eye(4), dt=0.1, q=0.0)
    _, P1 = predict(np.zeros(4), np.eye(4), dt=0.1, q=3.0)
    # Q adds q*dt^3/3 to position variance and q*dt to velocity variance
    np.testing.assert_allclose(P1[0, 0] - P0[0, 0], 3.0 * 0.1**3 / 3)
    np.testing.assert_allclose(P1[2, 2] - P0[2, 2], 3.0 * 0.1)


def test_predict_zero_dt_changes_nothing_and_inputs_untouched():
    x0, P0 = np.array([1.0, 2.0, 3.0, 4.0]), np.diag([1.0, 2.0, 3.0, 4.0])
    x, P = predict(x0.copy(), P0.copy(), dt=0.0, q=1.0)
    np.testing.assert_allclose(x, x0)
    np.testing.assert_allclose(P, P0)
    x2, _ = predict(x0, P0, dt=1.0, q=1.0)
    assert x2 is not x0
    np.testing.assert_allclose(x0, [1.0, 2.0, 3.0, 4.0])  # not modified in place


# --- update -----------------------------------------------------------------


def test_update_with_equal_trust_lands_halfway():
    # Prior variance 1, measurement variance 1 -> estimate moves halfway.
    x, P, nis = update(np.zeros(4), np.eye(4), np.array([1.0, 1.0]), np.zeros(2), H_POS, np.eye(2))
    np.testing.assert_allclose(x, [0.5, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(np.diag(P), [0.5, 0.5, 1.0, 1.0])
    assert nis == pytest.approx(1.0)  # y = [1, 1], S = 2 I -> 1/2 + 1/2


def test_update_trusts_the_more_certain_side():
    x, _, _ = update(
        np.zeros(4), np.eye(4), np.array([1.0, 0.0]), np.zeros(2), H_POS, 9 * np.eye(2)
    )
    assert x[0] == pytest.approx(0.1)  # K = 1 / (1 + 9)


def test_update_wraps_the_bearing_innovation():
    # Expected bearing -3.13 rad, measured +3.13 rad: only 0.023 rad apart.
    z, z_pred = np.array([10.0, 3.13]), np.array([10.0, -3.13])
    H = measurement_jacobian("range_bearing", np.array([-10.0, -0.1, 0, 0]), np.zeros(2))
    R = np.diag([0.3**2, 0.01**2])
    _, _, nis_wrapped = update(np.array([-10.0, -0.1, 0, 0]), np.eye(4), z, z_pred, H, R, 1)
    assert nis_wrapped < 10  # without wrapping the innovation would be 6.26 rad


def test_update_keeps_covariance_symmetric_positive_definite():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    P = A @ A.T + 0.1 * np.eye(4)
    _, P_new, _ = update(np.zeros(4), P, np.ones(2), np.zeros(2), H_POS, 0.01 * np.eye(2))
    np.testing.assert_allclose(P_new, P_new.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(P_new) > 0)
    assert np.trace(P_new) < np.trace(P)  # a measurement never adds uncertainty


# --- Jacobian (provided code) ------------------------------------------------


@pytest.mark.parametrize("model", ["position", "range_bearing"])
def test_jacobian_matches_finite_differences(model):
    x = np.array([12.0, -5.0, 3.0, 1.0])
    sensor = np.array([2.0, 0.5])
    H = measurement_jacobian(model, x, sensor)
    eps = 1e-6
    for j in range(4):
        dx = np.zeros(4)
        dx[j] = eps
        col = (measure(model, x + dx, sensor) - measure(model, x - dx, sensor)) / (2 * eps)
        np.testing.assert_allclose(H[:, j], col, atol=1e-7)


# --- the whole tracker on simulated data -------------------------------------


@pytest.fixture(scope="module")
def b1_run():
    result = simulate(default_scenario(seed=1))
    events, truth = from_simulation(result)
    tracker = B1Tracker(sensor_specs_from_config(result.config.sensors), q=0.2)
    return result, truth, tracker.run(events, oracle_association(truth))


def test_b1_tracks_every_target_consistently(b1_run):
    result, truth, tracker = b1_run
    assert set(tracker.tracks) == {1, 2, 3}
    for tid, track in tracker.tracks.items():
        s = score_track(track, result.truth[tid], truth)
        assert s.pos_rmse < 0.5, s  # metres; sensors are 0.15-0.5 m noisy
        assert 2.5 < s.mean_nees < 6.0, s  # honest covariance: about 4
        assert 1.4 < s.mean_nis < 2.8, s  # honest innovations: about 2


def test_b1_drops_out_of_sequence_measurements(b1_run):
    _, _, tracker = b1_run
    # The baseline throws away most slow lidar/camera data. T05 fixes that.
    assert tracker.stats.dropped_oosm > tracker.stats.updates


def test_tracker_rejects_anything_but_events(b1_run):
    _, truth, _ = b1_run
    tracker = B1Tracker({"s": SensorSpec("position", (0.0, 0.0), (1.0, 1.0))}, q=0.1)
    with pytest.raises(TypeError):
        tracker.process({"z": (1.0, 2.0)}, next(iter(truth.values())))


def test_tracker_refuses_truth_records(b1_run):
    # A1 / ADR-0003: the tracker gets a target id, never a truth record
    result, truth, _ = b1_run
    events, _ = from_simulation(result)
    tracker = B1Tracker(sensor_specs_from_config(result.config.sensors), q=0.2)
    with pytest.raises(TypeError, match="truth record"):
        tracker.process(events[0], truth[events[0].key])
