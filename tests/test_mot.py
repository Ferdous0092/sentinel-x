"""Tests for the Hungarian assignment and the multi-target tracker (T13)."""

import itertools

import numpy as np
import pytest

from sentinel_x.association import hungarian
from sentinel_x.mot import ClearMot, MotConfig, MultiTargetTracker


def _brute_force(c):
    """Most pairs first, then lowest total cost (what the gate-aware Hungarian returns)."""
    n, m = c.shape
    for k in range(min(n, m), 0, -1):
        best = None
        for rows in itertools.combinations(range(n), k):
            for cols in itertools.permutations(range(m), k):
                total = sum(c[r, q] for r, q in zip(rows, cols, strict=True))
                if np.isfinite(total) and (best is None or total < best):
                    best = total
        if best is not None:
            return k, best
    return 0, 0.0


def test_hungarian_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(150):
        n, m = rng.integers(1, 6, 2)
        c = rng.uniform(0, 10, (n, m))
        c[rng.random((n, m)) < 0.3] = np.inf
        pairs = hungarian(c)
        k, best = _brute_force(c)
        assert len(pairs) == k
        assert sum(c[i, j] for i, j in pairs) == pytest.approx(best)
        assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == k


def test_hungarian_beats_greedy():
    # greedy takes the 1.0 first and is then forced into 10.0; optimal is 2 + 2
    c = np.array([[1.0, 2.0], [2.0, 10.0]])
    assert hungarian(c) == [(0, 1), (1, 0)]
    assert hungarian(np.zeros((0, 3))) == []
    assert hungarian(np.full((2, 2), np.inf)) == []


def _truth(t):
    """Two cars passing each other on parallel lanes 4 m apart."""
    return {1: np.array([-20.0 + 8.0 * t, 2.0]), 2: np.array([20.0 - 6.0 * t, -2.0])}


def _run(seed, miss=0.2, clutter=1.0, frames=50):
    rng = np.random.default_rng(seed)
    tracker = MultiTargetTracker(MotConfig(radial_bias=0.0))
    metrics = ClearMot()
    for k in range(frames):
        t = 0.1 * k
        truth = _truth(t)
        dets = [p + rng.normal(0, 0.3, 2) for p in truth.values() if rng.random() > miss]
        dets += [rng.uniform(-30, 30, 2) for _ in range(rng.poisson(clutter))]
        confirmed = tracker.step(t, np.array(dets).reshape(-1, 2))
        metrics.update(
            list(truth), list(truth.values()), [c.track_id for c in confirmed],
            [c.x[:2] for c in confirmed],
        )  # fmt: skip
    return tracker, metrics


def test_tracker_follows_two_cars_through_misses_and_clutter():
    tracker, m = _run(seed=1)
    assert m.idsw == 0
    assert m.recall > 0.9
    assert m.mota > 0.8
    assert m.motp < 0.5
    long_tracks = [trk for trk in tracker.all_tracks if trk.confirmed and len(trk.history) > 30]
    assert len(long_tracks) == 2
    speeds = sorted(abs(trk.x[2]) for trk in long_tracks)
    assert speeds == pytest.approx([6.0, 8.0], abs=0.6)


def test_clutter_alone_confirms_almost_nothing():
    rng = np.random.default_rng(2)
    tracker = MultiTargetTracker()
    confirmed = 0
    for k in range(100):
        confirmed += len(tracker.step(0.1 * k, rng.uniform(-50, 50, (3, 2))))
    assert confirmed <= 5  # random points rarely line up three times in a row


def test_measurement_noise_is_wider_along_the_line_of_sight():
    tracker = MultiTargetTracker(MotConfig(radial_std=0.5, sideways_std=0.1, radial_bias=0.4))
    z, R = tracker.measurement(np.array([0.0, 10.0]))  # straight "north" of the pole
    np.testing.assert_allclose(z, [0.0, 10.4])  # moved outwards by the bias
    np.testing.assert_allclose(R, np.diag([0.1**2, 0.5**2]), atol=1e-12)


def test_clear_mot_counts():
    m = ClearMot(threshold=2.0)
    m.update([1, 2], [[0, 0], [10, 0]], [7], [[0.5, 0]])  # car 2 missed
    m.update([1, 2], [[0, 0], [10, 0]], [8, 9], [[0.2, 0], [30, 0]])  # id switch + ghost
    assert (m.gt, m.fn, m.fp, m.idsw, m.matches) == (4, 2, 1, 1, 2)
    assert m.mota == pytest.approx(1 - 4 / 4)
    assert m.motp == pytest.approx(0.35)
