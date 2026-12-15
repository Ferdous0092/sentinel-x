"""Tests for replaying CARLA recordings (T08). CARLA itself is not needed:
a small fake recording in the same CSV format is written on the fly."""

import csv

import numpy as np
import pytest

from sentinel_x.carla_replay import COLUMNS, load_recording, replay, select_targets
from sentinel_x.ekf import sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import ClockOffsetFault

DT = 0.02
T = 12.0


def _write_fake(path, offset_t=0.0):
    """Three cars: straight at 8 m/s, a 20 m circle at 6 m/s, and a parked one."""
    t = np.round(np.arange(0, T + 1e-9, DT), 6)
    rows = []
    for ti in t:
        rows.append((ti + offset_t, 11, "vehicle.a", -40 + 8 * ti, 5.0, 8.0, 0.0, 0.0))
        w = 6.0 / 20.0
        rows.append(
            (ti + offset_t, 12, "vehicle.b", 20 * np.cos(w * ti), 20 * np.sin(w * ti),
             -6 * np.sin(w * ti), 6 * np.cos(w * ti), 0.0)
        )  # fmt: skip
        rows.append((ti + offset_t, 13, "vehicle.c", 3.0, -4.0, 0.0, 0.0, 0.0))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)
    return path


@pytest.fixture
def fake(tmp_path):
    return _write_fake(tmp_path / "fake.csv")


def test_load_and_select(fake):
    vehicles = load_recording(fake)
    assert set(vehicles) == {11, 12, 13}
    assert vehicles[11].states.shape == (round(T / DT) + 1, 4)
    assert select_targets(vehicles) == [12, 11]  # parked car 13 skipped, closest first
    assert select_targets(vehicles, max_targets=1) == [12]


def test_replay_resamples_motion_onto_the_1ms_grid(fake):
    result = replay(fake)
    assert set(result.truth) == {11, 12}
    straight = result.truth[11]
    np.testing.assert_allclose(
        straight.state_at(3.217), [-40 + 8 * 3.217, 5.0, 8.0, 0.0], atol=1e-9
    )
    circle = result.truth[12]
    # linear interpolation of a 20 m circle at 20 ms steps: error well below 1 mm
    w, t = 0.3, 7.311
    np.testing.assert_allclose(
        circle.state_at(t)[:2], [20 * np.cos(w * t), 20 * np.sin(w * t)], atol=1e-3
    )


def test_recording_need_not_start_at_zero(tmp_path):
    result = replay(_write_fake(tmp_path / "late.csv", offset_t=100.0))
    np.testing.assert_allclose(result.truth[11].state_at(0.0)[0], -40.0)


def test_replayed_data_runs_through_the_tracker(fake):
    result = replay(fake, seed=3)
    events, truth = from_simulation(result)
    assert len(events) > 500
    specs = sensor_specs_from_config(result.config.sensors)
    tracker = FixedLagTracker(specs, 1.0, 150_000_000, timestamp_cov=True, adaptive_r=True)
    tracker.run(events, oracle_association(truth))
    grid = [seconds_to_ns(t) for t in np.arange(1.0, T - 0.5, 0.01)]
    for tid in (11, 12):
        s = score_current_time(tracker.tracks[tid], result.truth[tid], 1.0, grid)
        assert s.pos_rmse < 0.4, s


def test_faults_apply_to_replayed_data(fake):
    fault = ClockOffsetFault("lidar", 2.0, 6.0, offset=0.04)
    events, truth = from_simulation(replay(fake, faults=(fault,)))
    offsets = {truth[e.key].true_clock_offset_ns for e in events if e.sensor_id == "lidar"}
    assert offsets == {0, 40_000_000}


def test_bad_files_are_rejected(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected columns"):
        load_recording(p)
    p.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no data"):
        load_recording(p)
