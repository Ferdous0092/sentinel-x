"""Tests for the measurement event schema (T02, ADR-0003, ADR-0004)."""

import dataclasses

import numpy as np
import pytest

from sentinel_x import events as ev
from sentinel_x.sim import ClockOffsetFault, default_scenario, simulate


def _event(**overrides):
    fields = {
        "sensor_id": "lidar",
        "sequence_id": 0,
        "model": "position",
        "z": (1.5, -2.25),
        "capture_time_ns": 1_000_000_000,
        "arrival_time_ns": 1_060_000_000,
        "timestamp_std_ns": 1_000_000,
    }
    fields.update(overrides)
    return ev.MeasurementEvent(**fields)


@pytest.fixture(scope="module")
def sim_events():
    result = simulate(default_scenario(seed=3, duration=4.0))
    events, truth = ev.from_simulation(result)
    return result, events, truth


# --- time conversion -------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "ns"),
    [
        (0.0, 0),
        (1.0, 1_000_000_000),
        (0.033, 33_000_000),
        (-0.0005, -500_000),
        (20.013, 20_013_000_000),
    ],
)
def test_seconds_to_ns(seconds, ns):
    assert ev.seconds_to_ns(seconds) == ns
    assert isinstance(ev.seconds_to_ns(seconds), int)


def test_ns_round_trip_is_exact_on_the_ns_grid():
    for ns in (0, 1, 7, 999_999_999, 12_345_678_901, -42):
        assert ev.seconds_to_ns(ev.ns_to_seconds(ns)) == ns


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_seconds_to_ns_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        ev.seconds_to_ns(bad)


# --- validation: bad events are rejected ------------------------------------


def test_valid_event_and_helpers():
    e = _event()
    assert e.key == ("lidar", 0)
    assert e.apparent_latency_ns == 60_000_000
    np.testing.assert_array_equal(e.z_array, [1.5, -2.25])
    e.z_array[0] = 99.0  # a copy: the event is unchanged
    assert e.z == (1.5, -2.25)


def test_event_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        _event().capture_time_ns = 5


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"z": (1.0,)}, ValueError),  # wrong dimension
        ({"z": (1.0, 2.0, 3.0)}, ValueError),
        ({"z": (1.0, float("nan"))}, ValueError),
        ({"z": (1.0, float("inf"))}, ValueError),
        ({"z": [1.0, 2.0]}, TypeError),  # list, not tuple
        ({"model": "doppler"}, ValueError),
        ({"sensor_id": ""}, ValueError),
        ({"sequence_id": -1}, ValueError),
        ({"sequence_id": "1"}, TypeError),
        ({"timestamp_std_ns": -1}, ValueError),
        ({"capture_time_ns": 1.5}, TypeError),  # float seconds sneaking in
        ({"arrival_time_ns": 1.06}, TypeError),
        ({"capture_time_ns": True}, TypeError),
        ({"arrival_time_ns": 2**63}, ValueError),  # does not fit int64
    ],
)
def test_bad_events_are_rejected(overrides, error):
    with pytest.raises(error):
        _event(**overrides)


def test_negative_apparent_latency_is_allowed():
    # A sensor clock running ahead stamps "in the future". That is a fault to
    # detect later, not a malformed message, so the schema must accept it.
    e = _event(capture_time_ns=2_000_000_000, arrival_time_ns=1_000_000_000)
    assert e.apparent_latency_ns < 0


def test_make_accepts_numpy_arrays():
    e = ev.MeasurementEvent.make(
        sensor_id="radar",
        sequence_id=0,
        model="range_bearing",
        z=np.array([10.0, 0.1]),
        capture_time_ns=0,
        arrival_time_ns=1,
    )
    assert e.z == (10.0, 0.1)
    assert all(type(v) is float for v in e.z)


# --- stream checks ---------------------------------------------------------


def test_validate_stream_rejects_duplicates_and_time_travel():
    a = _event(sequence_id=0, arrival_time_ns=10)
    ev.validate_stream([a, _event(sequence_id=1, arrival_time_ns=10)])  # equal arrival ok
    ev.validate_stream([a, _event(sensor_id="radar", sequence_id=0, arrival_time_ns=20)])
    with pytest.raises(ValueError, match="duplicate message"):
        ev.validate_stream([a, _event(sequence_id=0, arrival_time_ns=20)])
    with pytest.raises(ValueError, match="before the previous"):
        ev.validate_stream([a, _event(sequence_id=1, arrival_time_ns=5)])


def test_order_key_is_deterministic_on_ties():
    a = _event(sequence_id=5, arrival_time_ns=100)
    b = _event(sequence_id=2, arrival_time_ns=100)
    c = _event(sequence_id=9, arrival_time_ns=50)
    d = _event(sensor_id="camera", sequence_id=7, arrival_time_ns=100)
    assert sorted([a, b, c, d], key=ev.MeasurementEvent.order_key) == [c, d, b, a]


# --- simulator adapter: truth is separated ----------------------------------


def test_tracker_facing_event_has_no_truth_fields():
    names = {f.name for f in dataclasses.fields(ev.MeasurementEvent)}
    assert not any("true" in n for n in names)
    assert "target_id" not in names  # association is truth (ADR-0003)


def test_from_simulation_keeps_order_and_links_truth(sim_events):
    result, events, truth = sim_events
    assert len(events) == len(truth) == len(result.measurements) > 0
    ev.validate_stream(events)
    for sensor in ("lidar", "radar", "camera"):
        ids = [e.sequence_id for e in events if e.sensor_id == sensor]
        assert ids == list(range(len(ids)))  # each sensor counts 0, 1, 2, ...
    for m, e in zip(result.measurements, events, strict=True):
        t = truth[e.key]
        assert e.sensor_id == m.sensor_id == t.sensor_id
        assert t.target_id == m.target_id
        assert e.z == tuple(m.z)
        assert e.capture_time_ns == round(m.t_stamp * 1e9)
        assert t.true_capture_time_ns == round(m.true_time * 1e9)


def test_declared_timestamp_std_comes_from_config(sim_events):
    result, events, _ = sim_events
    declared = {s.sensor_id: round(s.timestamp_jitter_std * 1e9) for s in result.config.sensors}
    assert all(e.timestamp_std_ns == declared[e.sensor_id] for e in events)


def test_clock_fault_is_recorded_in_truth_only():
    fault = ClockOffsetFault("lidar", t_start=1.0, t_end=3.0, offset=0.04)
    result = simulate(default_scenario(seed=3, duration=4.0, faults=(fault,)))
    events, truth = ev.from_simulation(result)
    offsets = {truth[e.key].true_clock_offset_ns for e in events if e.sensor_id == "lidar"}
    assert offsets == {0, 40_000_000}
    # The declared std stays the datasheet value even while the clock is wrong.
    assert {e.timestamp_std_ns for e in events if e.sensor_id == "lidar"} == {1_000_000}


# --- file round trip --------------------------------------------------------


def test_jsonl_round_trip_is_exact_and_deterministic(sim_events, tmp_path):
    _, events, _ = sim_events
    p1, p2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert ev.write_jsonl(p1, events) == len(events)
    ev.write_jsonl(p2, events)
    assert p1.read_bytes() == p2.read_bytes()  # same events -> same bytes
    assert b"\r\n" not in p1.read_bytes()  # LF on every OS
    assert ev.read_jsonl(p1) == events  # every float and int identical


def test_read_jsonl_rejects_bad_files(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        ev.read_jsonl(p)
    p.write_text('{"schema": "other", "version": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not a MeasurementEvent"):
        ev.read_jsonl(p)
    ev.write_jsonl(p, [_event()])
    text = p.read_text(encoding="utf-8")
    p.write_text(text.replace('"capture_time_ns": 1000000000', '"capture_time_ns": 1.0'), "utf-8")
    with pytest.raises(ValueError, match="line 2"):
        ev.read_jsonl(p)
