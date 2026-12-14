import numpy as np
import pytest

from sentinel_x.measurement_models import h_range_bearing, measure, wrap_angle


def test_position_model_returns_xy():
    np.testing.assert_allclose(
        measure("position", np.array([3.0, 4.0, 9.0, 9.0]), np.zeros(2)), [3, 4]
    )


def test_range_bearing_known_triangle():
    # 3-4-5 triangle, measured from a sensor at (1, 1).
    z = h_range_bearing(np.array([4.0, 5.0, 0.0, 0.0]), np.array([1.0, 1.0]))
    np.testing.assert_allclose(z, [5.0, np.arctan2(4.0, 3.0)])


def test_range_bearing_target_behind_sensor():
    z = h_range_bearing(np.array([-10.0, 0.0, 0.0, 0.0]), np.zeros(2))
    np.testing.assert_allclose(z, [10.0, np.pi])


@pytest.mark.parametrize(
    "angle, wrapped",
    [(0.0, 0.0), (np.pi + 0.1, -np.pi + 0.1), (-np.pi - 0.1, np.pi - 0.1), (4 * np.pi + 0.2, 0.2)],
)
def test_wrap_angle(angle, wrapped):
    assert wrap_angle(angle) == pytest.approx(wrapped)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        measure("sonar", np.zeros(4), np.zeros(2))
