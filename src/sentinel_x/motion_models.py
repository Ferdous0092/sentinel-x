"""Constant-velocity (CV) motion model in 2D.

State vector (4,):  x = [px, py, vx, vy]   (metres, metres/second)

The model is "white-noise acceleration": the target nominally moves at a
constant velocity, and an unknown acceleration a(t) pushes it around. a(t) is
modelled as continuous-time white noise with power spectral density ``q``
(units m^2/s^3) on each axis.

Discretising that model over a step ``dt`` gives the two matrices below
(Bar-Shalom, Li, Kirubarajan, "Estimation with Applications to Tracking and
Navigation", 2001, Sec. 6.2.2):

    x_k+1 = F(dt) x_k + w_k,     w_k ~ N(0, Q(dt))

The simulator generates ground truth from exactly this model (written out in
closed form for speed, see ``sim/trajectory.py``; a test checks that its
spread matches ``cv_process_noise``), and the filters will predict with these
functions. That is deliberate: in v0.1 the filter's motion model matches the
truth exactly, so any filter error we measure comes
from timing and sensor effects, not from model mismatch. This is the
favourable case and the README says so; manoeuvring targets come later.
"""

from __future__ import annotations

import numpy as np

STATE_DIM = 4


def cv_transition_matrix(dt: float) -> np.ndarray:
    """State transition F(dt): position += velocity * dt, velocity unchanged.

    ``dt`` may be negative. A negative step propagates the state *backwards*
    in time, which is exactly what out-of-sequence measurement handling
    needs when a measurement belongs to a time before the current estimate.
    """
    F = np.eye(STATE_DIM)
    F[0, 2] = dt
    F[1, 3] = dt
    return F


def cv_process_noise(dt: float, q: float) -> np.ndarray:
    """Process noise covariance Q(dt) for white-noise acceleration.

    Derived by integrating the continuous noise over the step:

        Q = q * [[dt^3/3, dt^2/2],
                 [dt^2/2, dt    ]]   (per axis, x and y independent)

    Intuition: a random acceleration acting over dt moves velocity by ~dt and
    position by ~dt^2/2, hence the powers of dt. Position and velocity errors
    are correlated (off-diagonal term) because the same acceleration causes
    both.

    Only ``dt >= 0`` is accepted. Going backwards in time (retrodiction for
    out-of-sequence measurements) needs a different noise treatment
    (Bar-Shalom 2002, "Update with out-of-sequence measurements"), and that
    belongs in the OOSM module rather than hidden behind a sign flip here.
    """
    if q < 0:
        raise ValueError(f"process noise density q must be >= 0, got {q}")
    if dt < 0:
        raise ValueError(f"dt must be >= 0 for process noise, got {dt}")
    t = dt
    block = q * np.array([[t**3 / 3.0, t**2 / 2.0], [t**2 / 2.0, t]])
    Q = np.zeros((STATE_DIM, STATE_DIM))
    # Interleave the 2x2 block into the [px, py, vx, vy] ordering:
    # index 0/2 is the x axis (pos, vel), index 1/3 is the y axis.
    for axis in (0, 1):
        idx = [axis, axis + 2]
        Q[np.ix_(idx, idx)] = block
    return Q
