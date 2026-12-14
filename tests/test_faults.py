import numpy as np
import pytest

from sentinel_x.sim import ClockOffsetFault, NoiseDegradationFault, simulate


def test_clock_offset_step_only_inside_window(make_config):
    fault = ClockOffsetFault("s", t_start=0.5, t_end=1.5, offset=0.04)
    for m in simulate(make_config(faults=(fault,))).measurements:
        expected = 0.04 if 0.5 <= m.true_time < 1.5 else 0.0
        assert m.t_stamp - m.true_time == pytest.approx(expected)
        assert m.true_clock_offset == pytest.approx(expected)


def test_clock_drift_grows_linearly():
    f = ClockOffsetFault("s", t_start=1.0, offset=0.01, drift_rate=0.002)
    assert f.offset_at(0.5) == 0.0
    assert f.offset_at(1.0) == pytest.approx(0.01)
    assert f.offset_at(6.0) == pytest.approx(0.01 + 0.002 * 5.0)


def test_clock_offset_does_not_change_arrival_or_measurement(make_config):
    """A wrong clock changes only the label. The fusion node's arrival clock
    and the physical measurement must be untouched."""
    clean = simulate(make_config()).measurements
    faulty = simulate(make_config(faults=(ClockOffsetFault("s", 0.0, offset=0.1),))).measurements
    for a, b in zip(clean, faulty, strict=True):
        assert a.t_arrival == b.t_arrival
        np.testing.assert_array_equal(a.z, b.z)


def test_clock_offset_error_equals_velocity_times_offset(make_config):
    """The physics C5 relies on. A filter that believes the stamp compares z
    with the truth at t_stamp. The apparent error is -v * offset: it scales
    with speed and points along the motion."""
    offset, v = 0.05, 10.0  # target moves at 10 m/s along x (see make_config)
    result = simulate(make_config(faults=(ClockOffsetFault("s", 0.0, offset=offset),)))
    traj = result.truth[1]
    for m in result.measurements:
        if m.t_stamp > result.config.duration:
            continue
        # Noise-free straight line, so the truth at t_stamp is easy to write down.
        x_at_stamp = traj.states[0, 0] + v * m.t_stamp
        assert m.z[0] - x_at_stamp == pytest.approx(-v * offset)
        assert m.z[1] == pytest.approx(0.0)


def test_noise_degradation_scales_std_inside_window(make_config):
    fault = NoiseDegradationFault("s", t_start=100.0, t_end=200.0, noise_scale=4.0)
    cfg = make_config(duration=300.0, sensor={"noise_std": (0.1, 0.1)}, faults=(fault,))
    result = simulate(cfg)
    inside, outside = [], []
    for m in result.measurements:
        r = m.z - result.truth[1].state_at(m.true_time)[:2]
        (inside if 100.0 <= m.true_time < 200.0 else outside).append(r)
        assert m.true_noise_scale == (4.0 if 100.0 <= m.true_time < 200.0 else 1.0)
    assert np.std(inside) == pytest.approx(0.4, rel=0.07)
    assert np.std(outside) == pytest.approx(0.1, rel=0.07)


def test_noise_degradation_does_not_touch_timestamps(make_config):
    fault = NoiseDegradationFault("s", 0.0, noise_scale=5.0)
    for m in simulate(make_config(faults=(fault,))).measurements:
        assert m.t_stamp == m.true_time


def test_overlapping_faults_combine(make_config):
    faults = (
        ClockOffsetFault("s", 0.0, offset=0.01),
        ClockOffsetFault("s", 0.0, offset=0.02),
        NoiseDegradationFault("s", 0.0, noise_scale=2.0),
        NoiseDegradationFault("s", 0.0, noise_scale=3.0),
    )
    m = simulate(make_config(faults=faults)).measurements[0]
    assert m.true_clock_offset == pytest.approx(0.03)  # offsets add
    assert m.true_noise_scale == pytest.approx(6.0)  # scales multiply


def test_fault_validation(make_config):
    with pytest.raises(ValueError):
        ClockOffsetFault("s", t_start=2.0, t_end=1.0)
    with pytest.raises(ValueError):
        NoiseDegradationFault("s", 0.0, noise_scale=0.0)
    with pytest.raises(ValueError, match="unknown sensor"):
        make_config(faults=(ClockOffsetFault("nope", 0.0, offset=0.1),))
