import numpy as np

from sentinel_x.mot import MotConfig, MultiTargetTracker
from sentinel_x.radar_detection import RadarDetection
from sentinel_x.radar_tracking import RadarUpdateConfig, radar_update, range_rate


def test_range_rate_and_jacobian():
    x = np.array([10.0, 5.0, -3.0, 2.0])
    s = np.array([1.0, -1.0])
    h, J = range_rate(x, s)
    d = x[:2] - s
    assert np.isclose(h, d @ x[2:] / np.linalg.norm(d))
    eps = 1e-6
    numeric = [(range_rate(x + eps * e, s)[0] - h) / eps for e in np.eye(4)]
    assert np.allclose(J[0], numeric, atol=1e-5)


def _tracker_with_track(x, t=0.0):
    tracker = MultiTargetTracker(MotConfig())
    tracker.step(t, np.array([x[:2]]))
    trk = tracker.tracks[0]
    trk.x = np.array(x, dtype=float)
    return tracker, trk


def test_radar_fixes_the_radial_speed():
    # car 30 m ahead, really driving away at 8 m/s; the track believes it stands still
    tracker, trk = _tracker_with_track([30.0, 0.0, 0.0, 0.0])
    config = RadarUpdateConfig(along_bias=0.0)
    for _ in range(5):
        det = RadarDetection(30.0, 0.0, 8.0, 3)
        pairs = radar_update(tracker, trk.t, [det], np.zeros(2), config)
        assert pairs == [(0, 0)]
    assert abs(trk.x[2] - 8.0) < 0.5  # radial = x direction here
    assert abs(trk.x[1]) < 1e-6  # position is NOT moved sideways by the radar


def test_sign_convention():
    tracker, trk = _tracker_with_track([30.0, 0.0, 0.0, 0.0])
    radar_update(tracker, 0.0, [RadarDetection(30.0, 0.0, 8.0, 3)], np.zeros(2),
                 RadarUpdateConfig(along_bias=0.0, sign=-1.0))  # fmt: skip
    assert trk.x[2] < 0  # the same reading means "coming closer" with the other convention


def test_far_detection_is_gated_out():
    tracker, trk = _tracker_with_track([30.0, 0.0, 5.0, 0.0])
    before = trk.x.copy()
    pairs = radar_update(tracker, 0.0, [RadarDetection(30.0, 20.0, 5.0, 3)], np.zeros(2))
    assert pairs == []
    assert np.allclose(trk.x, before)


def test_wrong_speed_is_gated_out_once_the_track_knows_its_speed():
    tracker, trk = _tracker_with_track([30.0, 0.0, 8.0, 0.0])
    trk.P[2:, 2:] = np.eye(2) * 0.1
    pairs = radar_update(tracker, 0.0, [RadarDetection(30.0, 0.0, -8.0, 3)], np.zeros(2),
                         RadarUpdateConfig(along_bias=0.0))  # fmt: skip
    assert pairs == []


def test_tracks_are_predicted_to_the_radar_time():
    tracker, trk = _tracker_with_track([30.0, 0.0, 5.0, 0.0])
    radar_update(tracker, 0.05, [], np.zeros(2))
    assert trk.t == 0.05
    assert np.isclose(trk.x[0], 30.25)
