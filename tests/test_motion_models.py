import numpy as np
import pytest

from sentinel_x.motion_models import cv_process_noise, cv_transition_matrix


def test_transition_moves_position_by_velocity_times_dt():
    x = np.array([1.0, 2.0, 3.0, -4.0])
    np.testing.assert_allclose(cv_transition_matrix(0.5) @ x, [2.5, 0.0, 3.0, -4.0])


def test_transition_composes_over_steps():
    # F(a) F(b) = F(a + b): two short steps equal one long step.
    np.testing.assert_allclose(
        cv_transition_matrix(0.2) @ cv_transition_matrix(0.3), cv_transition_matrix(0.5)
    )


def test_transition_negative_dt_is_inverse():
    np.testing.assert_allclose(
        cv_transition_matrix(-0.7) @ cv_transition_matrix(0.7), np.eye(4), atol=1e-12
    )


@pytest.mark.parametrize("dt", [0.001, 0.1, 1.0, 5.0])
def test_process_noise_is_symmetric_positive_semidefinite(dt):
    Q = cv_process_noise(dt, q=0.8)
    np.testing.assert_allclose(Q, Q.T)
    assert np.linalg.eigvalsh(Q).min() >= -1e-12


def test_process_noise_known_values_and_axis_layout():
    Q = cv_process_noise(2.0, q=3.0)
    # Per axis: q * [[dt^3/3, dt^2/2], [dt^2/2, dt]] = 3 * [[8/3, 2], [2, 2]]
    expected_axis = np.array([[8.0, 6.0], [6.0, 6.0]])
    np.testing.assert_allclose(Q[np.ix_([0, 2], [0, 2])], expected_axis)  # x axis
    np.testing.assert_allclose(Q[np.ix_([1, 3], [1, 3])], expected_axis)  # y axis
    # x and y are independent.
    assert Q[0, 1] == Q[0, 3] == Q[2, 1] == Q[2, 3] == 0.0


def test_process_noise_composes_over_steps():
    # Exact discretisation: Q(a+b) = F(b) Q(a) F(b)^T + Q(b).
    # This property is why the simulator may slice time arbitrarily.
    a, b, q = 0.3, 0.45, 1.7
    F_b = cv_transition_matrix(b)
    np.testing.assert_allclose(
        F_b @ cv_process_noise(a, q) @ F_b.T + cv_process_noise(b, q),
        cv_process_noise(a + b, q),
    )


def test_process_noise_zero_dt_is_zero():
    np.testing.assert_array_equal(cv_process_noise(0.0, q=1.0), np.zeros((4, 4)))


def test_process_noise_rejects_bad_input():
    with pytest.raises(ValueError):
        cv_process_noise(0.1, q=-1.0)
    with pytest.raises(ValueError):
        cv_process_noise(-0.1, q=1.0)
