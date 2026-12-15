"""Tests for clock-fault isolation C5 (T10)."""

import numpy as np
import pytest

from sentinel_x.ekf import B1Tracker, sensor_specs_from_config
from sentinel_x.events import from_simulation
from sentinel_x.fault_isolation import ClockIsolator, ClockMonitor, timing_direction
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import ClockOffsetFault, default_scenario, simulate, with_timestamp_jitter

S = np.eye(2) * 0.15**2
LAG = 150_000_000


def _feed(target, delta, n, rng, speed=8.0):
    """Innovations a sensor with clock offset ``delta`` would produce."""
    for k in range(n):
        heading = 0.01 * k
        J = speed * np.array([np.cos(heading), np.sin(heading)])
        y = -J * delta + rng.multivariate_normal(np.zeros(2), S)
        target.update(y, J, S) if isinstance(target, ClockMonitor) else None
        yield y, J


def test_timing_direction_is_h_times_velocity():
    H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    x = np.array([5.0, 6.0, 3.0, -4.0])
    np.testing.assert_allclose(timing_direction(H, x), [3.0, -4.0])
    np.testing.assert_allclose(timing_direction(H, np.array([5.0, 6.0, 0, 0])), [0.0, 0.0])


def test_monitor_recovers_known_offset():
    rng = np.random.default_rng(0)
    m = ClockMonitor(forget=0.99)
    list(_feed(m, 0.04, 300, rng))
    assert m.delta == pytest.approx(0.04, abs=3 * m.std)
    assert m.std < 0.01


def test_monitor_without_motion_knows_nothing():
    m = ClockMonitor()
    assert m.delta == 0.0 and m.std == float("inf")
    m.update(np.array([0.3, -0.2]), np.zeros(2), S)  # parked target: J = 0
    assert m.A == 0.0 and m.delta == 0.0


def test_bad_settings_rejected():
    with pytest.raises(ValueError):
        ClockMonitor(forget=1.0)
    with pytest.raises(ValueError):
        ClockIsolator(("a", "b", "c"), z_threshold=2.0, z_release=3.0)


def _isolator_run(offsets, n=200, seed=1):
    rng = np.random.default_rng(seed)
    iso = ClockIsolator(tuple(offsets))
    feeds = {sid: _feed(None, d, n, rng) for sid, d in offsets.items()}
    for _ in range(n):
        for sid, gen in feeds.items():
            y, J = next(gen)
            iso.update(sid, y, J, S)
    return iso


def test_isolator_flags_only_the_wrong_clock():
    # the fused state is pulled ~4 ms towards the late lidar, so the good
    # sensors look -4 ms early; the median removes that
    iso = _isolator_run({"camera": -0.004, "lidar": 0.036, "radar": -0.004})
    assert iso.clock_fault("lidar")
    assert not iso.clock_fault("camera") and not iso.clock_fault("radar")
    delta, _ = iso.offset("lidar")
    assert delta == pytest.approx(0.04, abs=0.01)


def test_isolator_quiet_when_all_clocks_agree():
    iso = _isolator_run({"camera": 0.0, "lidar": 0.0, "radar": 0.0})
    assert not any(iso.clock_fault(s) for s in ("camera", "lidar", "radar"))


def _set(monitor, delta, std, A=1000.0):
    """Put a monitor into a known state: offset ``delta`` with error ``std``."""
    monitor.A, monitor.b, monitor.C = A, delta * A, (std * A) ** 2


def test_hysteresis_keeps_flag_until_well_below_threshold():
    iso = ClockIsolator(("camera", "lidar", "radar"))
    for sid in ("camera", "radar"):
        _set(iso.monitors[sid], 0.0, 0.001)
    lidar = iso.monitors["lidar"]
    _set(lidar, 0.030, 0.006)  # 0.030 / hypot(0.006, 0.001) = 4.9 sigma
    assert iso._judge("lidar")
    iso._flagged["lidar"] = True
    _set(lidar, 0.018, 0.006)  # 3 sigma: below 4 but above the release level 2
    assert iso._judge("lidar")  # stays flagged
    iso._flagged["lidar"] = False
    assert not iso._judge("lidar")  # but would not have been flagged fresh
    iso._flagged["lidar"] = True
    _set(lidar, 0.008, 0.006)  # 1.3 sigma: released
    assert not iso._judge("lidar")


def test_small_offsets_are_ignored_even_if_significant():
    iso = ClockIsolator(("camera", "lidar", "radar"))
    for sid in ("camera", "radar"):
        _set(iso.monitors[sid], 0.0, 0.0001)
    _set(iso.monitors["lidar"], 0.003, 0.0001)  # 30 sigma, but only 3 ms
    assert not iso._judge("lidar")


def _scenario(faults, seed=1):
    config = with_timestamp_jitter(default_scenario(seed=seed, faults=faults), 0.02, 2.0)
    result = simulate(config)
    events, truth = from_simulation(result)
    return result, events, truth, sensor_specs_from_config(result.config.sensors)


def test_off_by_default_and_identical_when_off():
    result, events, truth, specs = _scenario(())
    a = B1Tracker(specs, 0.2, timestamp_cov=True, adaptive_r=True).run(
        events, oracle_association(truth)
    )
    assert a.clock_log == []
    b = FixedLagTracker(specs, 0.2, LAG, timestamp_cov=True).run(events, oracle_association(truth))
    c = FixedLagTracker(specs, 0.2, LAG, timestamp_cov=True, isolate_timing=False)
    c.run(events, oracle_association(truth))
    for tid in b.tracks:
        np.testing.assert_array_equal(b.tracks[tid].x, c.tracks[tid].x)


def test_no_false_alarm_on_clean_data():
    _, events, truth, specs = _scenario(())
    t = FixedLagTracker(
        specs, 0.2, LAG, timestamp_cov=True, adaptive_r=True, isolate_timing=True
    ).run(events, oracle_association(truth))
    assert t.inner.clock_log
    assert not any(row[4] for row in t.inner.clock_log)


def test_lidar_clock_fault_is_isolated():
    fault = ClockOffsetFault("lidar", t_start=5.0, t_end=15.0, offset=0.04)
    _, events, truth, specs = _scenario((fault,))
    t = FixedLagTracker(
        specs, 0.2, LAG, timestamp_cov=True, adaptive_r=True, isolate_timing=True
    ).run(events, oracle_association(truth))
    log = t.inner.clock_log
    lidar_in = [f for tn, s, _d, _sd, f in log if s == "lidar" and 7e9 <= tn < 15e9]
    others = [f for _tn, s, _d, _sd, f in log if s != "lidar"]
    before = [f for tn, s, _d, _sd, f in log if s == "lidar" and tn < 5e9]
    assert np.mean(lidar_in) > 0.8
    assert not any(others) and not any(before)
