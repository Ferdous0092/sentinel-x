"""Ground-truth target motion.

Targets follow the constant-velocity, white-noise-acceleration model from
:mod:`sentinel_x.motion_models`. The scenario simulates them on a fine,
fixed physics grid (1 ms by default) and snaps sensor capture times onto that
grid. So every measurement is made from the exact true state at its true
capture time, nothing is interpolated, and the truth does not change when a
sensor is added or removed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sentinel_x.motion_models import STATE_DIM

#: Two times closer than this (seconds) are treated as the same instant.
#: 1 ns matches the resolution of real sensor timestamps (e.g. ROS 2, PTP).
TIME_RESOLUTION = 1e-9


@dataclass(frozen=True)
class TargetConfig:
    """One moving object.

    Attributes:
        target_id: Unique integer id. Measurements carry it, so v0.1 assumes
            *known data association* (the tracker is told which object each
            measurement belongs to). Association is a separate problem.
        initial_state: [px, py, vx, vy] at t = 0, in m and m/s.
        accel_noise_density: ``q`` in m^2/s^3. Larger means the target's
            velocity wanders more. Over T seconds the velocity drifts by
            roughly sqrt(q * T) m/s (1 sigma).
    """

    target_id: int
    initial_state: tuple[float, float, float, float]
    accel_noise_density: float = 0.2

    def __post_init__(self) -> None:
        if len(self.initial_state) != STATE_DIM:
            raise ValueError(f"initial_state must have {STATE_DIM} entries")
        if self.accel_noise_density < 0:
            raise ValueError("accel_noise_density must be >= 0")


@dataclass(frozen=True, eq=False)
class Trajectory:
    """True states of one target at a set of sorted times.

    ``states[i]`` is the state at ``times[i]``.
    """

    target_id: int
    times: np.ndarray  # shape (N,)
    states: np.ndarray  # shape (N, 4)

    def state_at(self, t: float) -> np.ndarray:
        """Exact true state at time ``t``.

        Raises ``KeyError`` if ``t`` is not one of the simulated times. We do
        not interpolate on purpose: under random acceleration, linear
        interpolation between two samples is *not* the true state, and silently
        returning it would bias evaluation.
        """
        i = int(np.searchsorted(self.times, t - TIME_RESOLUTION / 2))
        if i < len(self.times) and abs(self.times[i] - t) <= TIME_RESOLUTION / 2:
            return self.states[i].copy()
        raise KeyError(f"t={t} is not a simulated time for target {self.target_id}")


def simulate_trajectory(
    config: TargetConfig, times: np.ndarray, rng: np.random.Generator
) -> Trajectory:
    """Propagate the CV model through ``times`` (strictly increasing, from 0).

    Per step of length dt, the model x_next = F(dt) x + w, w ~ N(0, Q(dt)),
    written out per axis is:

        v_next = v + w_v
        p_next = p + dt * v + w_p

    so velocity is a running sum of velocity noise, and position is a running
    sum of (dt * previous velocity + position noise). That lets us compute all
    steps at once with ``np.cumsum`` instead of a slow Python loop, which
    matters because the simulator uses a 1 ms physics step.

    Sampling w ~ N(0, Q(dt)): per axis, Q is the 2x2 block
    q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]. Its Cholesky factor L (Q = L L^T) is

        L = sqrt(q) * [[sqrt(dt^3/3),     0          ],
                       [sqrt(3 dt) / 2,   sqrt(dt)/2 ]]

    so with two independent standard normals n1, n2:
        w_p = L[0,0] n1,    w_v = L[1,0] n1 + L[1,1] n2.
    The shared n1 is what makes position and velocity noise correlated.
    ``tests/test_trajectory.py`` checks the resulting spread against Q.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) == 0:
        raise ValueError("times must be a non-empty 1-D array")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
    if abs(times[0]) > TIME_RESOLUTION:
        raise ValueError("times must start at 0, where initial_state is defined")

    dt = np.diff(times)[:, None]  # shape (N-1, 1), broadcasts over the x/y axes
    q = config.accel_noise_density
    # Standard normals for every step, both axes, two per axis: (N-1, 2, 2).
    # Drawn in one call, so a longer run reuses the same numbers for its
    # first steps and simply extends the trajectory.
    n = rng.standard_normal((len(dt), 2, 2))
    w_p = np.sqrt(q * dt**3 / 3.0) * n[:, :, 0]
    w_v = np.sqrt(3.0 * q * dt) / 2.0 * n[:, :, 0] + np.sqrt(q * dt) / 2.0 * n[:, :, 1]

    p0 = np.asarray(config.initial_state[:2], dtype=float)
    v0 = np.asarray(config.initial_state[2:], dtype=float)
    # Velocity at every time: v0 plus the accumulated velocity noise.
    v = np.vstack([v0, v0 + np.cumsum(w_v, axis=0)])  # (N, 2)
    # Position: each step adds dt * (velocity at the *start* of the step) + w_p.
    p = np.vstack([p0, p0 + np.cumsum(dt * v[:-1] + w_p, axis=0)])  # (N, 2)

    states = np.hstack([p, v])  # columns: px, py, vx, vy
    return Trajectory(target_id=config.target_id, times=times, states=states)
