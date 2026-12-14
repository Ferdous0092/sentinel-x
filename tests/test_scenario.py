import numpy as np
import pytest

from sentinel_x.sim import (
    ScenarioConfig,
    SensorConfig,
    TargetConfig,
    default_scenario,
    out_of_sequence_mask,
    simulate,
)
from sentinel_x.sim.sensors import Measurement


def _fingerprint(result, skip_sensor=None):
    return [
        (m.sensor_id, m.target_id, m.t_stamp, m.t_arrival, *m.z)
        for m in result.measurements
        if m.sensor_id != skip_sensor
    ]


def test_measurements_are_in_arrival_order():
    arrivals = [m.t_arrival for m in simulate(default_scenario()).measurements]
    assert arrivals == sorted(arrivals)


def test_same_seed_is_reproducible():
    assert _fingerprint(simulate(default_scenario(seed=3))) == _fingerprint(
        simulate(default_scenario(seed=3))
    )


def test_different_seed_differs():
    assert _fingerprint(simulate(default_scenario(seed=3))) != _fingerprint(
        simulate(default_scenario(seed=4))
    )


def test_adding_a_sensor_leaves_other_streams_unchanged():
    base = default_scenario(seed=5)
    extra = SensorConfig("extra", "position", rate_hz=7.0, noise_std=(1.0, 1.0))
    bigger = ScenarioConfig(
        duration=base.duration, targets=base.targets, sensors=(*base.sensors, extra), seed=5
    )
    r1, r2 = simulate(base), simulate(bigger)
    assert _fingerprint(r1) == _fingerprint(r2, skip_sensor="extra")
    # Ground truth is identical too.
    for tid, traj in r1.truth.items():
        np.testing.assert_array_equal(traj.states, r2.truth[tid].states)


def test_capture_times_are_snapped_to_physics_grid():
    result = simulate(default_scenario(duration=2.0))
    sim_dt = result.config.sim_dt
    for m in result.measurements:
        assert m.true_time / sim_dt == pytest.approx(round(m.true_time / sim_dt), abs=1e-6)


def test_truth_available_at_eval_grid_and_every_capture():
    result = simulate(default_scenario(duration=5.0))
    assert result.eval_times[0] == 0.0 and result.eval_times[-1] == pytest.approx(5.0)
    for m in result.measurements:
        result.truth[m.target_id].state_at(m.true_time)  # must not raise
    for t in result.eval_times:
        result.truth[1].state_at(t)


def test_default_scenario_produces_out_of_sequence_measurements():
    """The slow camera next to the fast radar must create OOSMs, otherwise
    the OOSM module would have nothing to do."""
    result = simulate(default_scenario())
    mask = out_of_sequence_mask(result.measurements)
    assert mask.any()
    # Radar is the fastest pipeline, so it should rarely be the late one.
    sensors = np.array([m.sensor_id for m in result.measurements])
    assert mask[sensors == "camera"].mean() > mask[sensors == "radar"].mean()


def _m(target_id, t_stamp, t_arrival):
    return Measurement(
        "s", target_id, "position", np.zeros(2), t_stamp, t_arrival, t_stamp, 0.0, 1.0
    )


def test_out_of_sequence_mask_logic():
    ms = [
        _m(1, 0.10, 0.11),
        _m(1, 0.20, 0.21),
        _m(1, 0.15, 0.25),  # older than 0.20, which already arrived -> OOSM
        _m(2, 0.12, 0.26),  # different target: in sequence for target 2
        _m(1, 0.30, 0.31),
    ]
    np.testing.assert_array_equal(out_of_sequence_mask(ms), [False, False, True, False, False])


def test_no_oosm_with_single_sensor_and_no_jitter(make_config):
    result = simulate(make_config(sensor={"latency_min": 0.05}))
    assert not out_of_sequence_mask(result.measurements).any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration": 0.0},
        {"eval_dt": 0.0105},  # not a multiple of sim_dt
        {"targets": (TargetConfig(1, (0, 0, 0, 0)), TargetConfig(1, (1, 1, 0, 0)))},
    ],
)
def test_scenario_validation(kwargs):
    base = default_scenario()
    args = {"duration": 1.0, "targets": base.targets, "sensors": base.sensors, **kwargs}
    with pytest.raises(ValueError):
        ScenarioConfig(**args)
