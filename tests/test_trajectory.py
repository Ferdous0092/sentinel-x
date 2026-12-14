import numpy as np
import pytest

from sentinel_x.motion_models import cv_process_noise
from sentinel_x.sim import TargetConfig, simulate_trajectory


def test_noise_free_target_moves_in_straight_line(rng):
    cfg = TargetConfig(1, (1.0, 2.0, 3.0, -1.0), accel_noise_density=0.0)
    times = np.array([0.0, 0.5, 1.0, 2.5])
    traj = simulate_trajectory(cfg, times, rng)
    for t, x in zip(times, traj.states, strict=True):
        np.testing.assert_allclose(x, [1 + 3 * t, 2 - t, 3, -1])


def test_state_at_returns_exact_stored_state(rng):
    cfg = TargetConfig(1, (0.0, 0.0, 1.0, 1.0))
    traj = simulate_trajectory(cfg, np.array([0.0, 0.1, 0.2]), rng)
    np.testing.assert_array_equal(traj.state_at(0.1), traj.states[1])


def test_state_at_refuses_to_interpolate(rng):
    cfg = TargetConfig(1, (0.0, 0.0, 1.0, 1.0))
    traj = simulate_trajectory(cfg, np.array([0.0, 0.1, 0.2]), rng)
    with pytest.raises(KeyError):
        traj.state_at(0.15)


def test_random_walk_spread_matches_process_noise():
    """Statistical check: over many runs, the spread of the final state must
    match Q(T). If F or Q were wrong (e.g. a missing factor 1/3), this fails."""
    q, T, runs = 2.0, 1.0, 4000
    cfg = TargetConfig(1, (0.0, 0.0, 0.0, 0.0), accel_noise_density=q)
    times = np.linspace(0.0, T, 11)  # 10 steps of 0.1 s
    rng = np.random.default_rng(7)
    finals = np.array([simulate_trajectory(cfg, times, rng).states[-1] for _ in range(runs)])
    empirical = np.cov(finals.T)
    expected = cv_process_noise(T, q)
    # ~4000 samples give a few percent sampling error; 10 % tolerance is safe.
    np.testing.assert_allclose(np.diag(empirical), np.diag(expected), rtol=0.1)
    assert empirical[0, 2] == pytest.approx(expected[0, 2], rel=0.1)


@pytest.mark.parametrize(
    "times",
    [np.array([]), np.array([0.0, 0.2, 0.1]), np.array([0.1, 0.2]), np.array([0.0, 0.0])],
)
def test_rejects_bad_time_axis(times, rng):
    with pytest.raises(ValueError):
        simulate_trajectory(TargetConfig(1, (0.0, 0.0, 0.0, 0.0)), times, rng)


def test_target_config_validation():
    with pytest.raises(ValueError):
        TargetConfig(1, (0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TargetConfig(1, (0.0, 0.0, 0.0, 0.0), accel_noise_density=-1.0)
