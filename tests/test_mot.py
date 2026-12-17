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
    # coasting tracks are not reported (report_misses=1), so missed frames
    # cost recall; the identity survives them (idsw == 0)
    assert m.recall >= 0.85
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


def test_idf1_is_perfect_for_one_steady_track():
    m = ClearMot()
    for k in range(10):
        m.update([1, 2], [[k, 0], [k, 10]], [5, 6], [[k + 0.1, 0], [k, 10.2]])
    assert (m.idsw, m.idtp) == (0, 20)
    assert m.idf1 == pytest.approx(1.0)


def test_idf1_punishes_a_switch_by_how_long_it_lasts():
    """One car, track 7 for 5 frames, then track 8 for 5 frames: a single
    identity switch costs MOTA only 1/10, but half the frames are on the
    'wrong' track, so IDF1 is 0.5."""
    m = ClearMot()
    for k in range(10):
        m.update([1], [[k, 0]], [7 if k < 5 else 8], [[k, 0.3]])
    assert m.idsw == 1
    assert m.mota == pytest.approx(0.9)
    assert m.identity_pairs() in ({1: 7}, {1: 8})
    assert m.idtp == 5
    assert (m.idf1, m.idr, m.idp) == (pytest.approx(0.5),) * 3


def test_idf1_counts_ghosts_and_misses():
    m = ClearMot()
    for k in range(4):  # car tracked, plus a ghost far away
        m.update([1], [[k, 0]], [3, 4], [[k, 0.1], [40, 40]])
    for k in range(4, 8):  # car missed
        m.update([1], [[k, 0]], [], [])
    assert (m.gt, m.hyp, m.idtp) == (8, 8, 4)
    assert m.idr == pytest.approx(0.5)  # half the car-frames on its track
    assert m.idp == pytest.approx(0.5)  # half the track-frames are the ghost
    assert m.idf1 == pytest.approx(2 * 4 / 16)


def test_identity_pairing_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(20):
        m = ClearMot()
        for _ in range(15):  # 3 cars near 4 tracks, positions shuffled
            gt = rng.uniform(0, 4, size=(3, 2))
            hyp = rng.uniform(0, 4, size=(4, 2))
            m.update([1, 2, 3], gt, [10, 11, 12, 13], hyp)
        best = max(
            sum(m._together.get((g, h), 0) for g, h in zip([1, 2, 3], perm, strict=True))
            for perm in itertools.permutations([10, 11, 12, 13], 3)
        )
        assert m.idtp == best


def test_track_remembers_which_detection_it_used():
    tracker = MultiTargetTracker(MotConfig())
    tracker.step(0.0, np.array([[10.0, 0.0], [0.0, 20.0]]))
    (a, b) = tracker.tracks
    assert (a.last_detection, b.last_detection) == (0, 1)
    tracker.step(0.1, np.array([[0.0, 20.1]]))  # only the second car seen
    assert b.last_detection == 0
    assert a.last_detection is None  # coasted


def _straight_then(config, jump, hidden=3, frames=40):
    """One car driving +x at 5 m/s, 20 m from the pole; after frame 20 it is
    hidden for ``hidden`` frames and comes back ``jump`` metres further ahead
    than predicted (it sped up while hidden). Along x is SIDEWAYS for the pole
    here, the lidar's precise direction, so the strict gate is tight."""
    tracker = MultiTargetTracker(config)
    ids = []
    for k in range(frames):
        t = 0.1 * k
        x = -10.0 + 5.0 * t + (jump if k >= 20 else 0.0)
        dets = [] if 20 <= k < 20 + hidden else [[x, 20.0]]
        confirmed = tracker.step(t, np.array(dets).reshape(-1, 2))
        ids.append([c.track_id for c in confirmed])
    return ids


def test_second_round_finds_a_car_that_came_back_beside_its_prediction():
    strict = _straight_then(MotConfig(q=0.05, max_misses=10, second_gate_m=None), jump=2.0)
    loose = _straight_then(MotConfig(q=0.05, max_misses=10, second_gate_m=3.0), jump=2.0)
    assert {i for frame in strict[30:] for i in frame} == {2}  # the car got a new identity
    assert {i for frame in loose[5:] for i in frame} == {1}  # one identity all the way


def test_report_misses_hides_coasting_tracks_but_keeps_them():
    ids = _straight_then(MotConfig(max_misses=10, report_misses=1), jump=0.0, hidden=5)
    assert ids[19] == [1] and ids[20] == [1]  # 0 and 1 misses: still reported
    assert ids[21] == [] and ids[24] == []  # coasting longer: hidden
    assert ids[25] == [1]  # found again, same identity


def test_memory_options_do_not_change_tracking():
    rng = np.random.default_rng(3)
    frames = [
        np.array([[10.0 + 0.8 * k, 5.0], [20.0, -4.0 + 0.5 * k]]) + rng.normal(0, 0.1, (2, 2))
        for k in range(40)
    ]
    full = MultiTargetTracker()
    lean = MultiTargetTracker(keep_history=False, keep_finished=False)
    for k, dets in enumerate(frames):
        a = full.step(0.1 * k, dets[: 1 if 15 <= k < 35 else 2])
        b = lean.step(0.1 * k, dets[: 1 if 15 <= k < 35 else 2])
        assert [t.track_id for t in a] == [t.track_id for t in b]
        for ta, tb in zip(a, b, strict=True):
            np.testing.assert_array_equal(ta.x, tb.x)
    assert all(not t.history for t in lean.tracks)
    assert not lean.finished and full.finished
