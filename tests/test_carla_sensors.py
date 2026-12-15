"""Tests for reading CARLA sensor recordings (T11). CARLA is not needed: a
small fake recording folder is written on the fly."""

import csv
import json

import numpy as np
import pytest

from sentinel_x.carla_sensors import SensorRun, TruthBox, radar_to_cartesian, to_rig

RIG = np.array([100.0, 50.0, 0.5])  # CARLA world location of the pole's foot


def _yaw_matrix(yaw_deg, location):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    m[:3, 3] = location
    return m


def test_to_rig_shifts_and_flips_y():
    m = _yaw_matrix(0.0, RIG + [0, 0, 4.0])
    out = to_rig(np.array([[10.0, 3.0, -4.0]]), m, RIG)
    np.testing.assert_allclose(out, [[10.0, -3.0, 0.0]])


def test_to_rig_applies_sensor_yaw():
    # sensor turned 90 deg (CARLA yaw): its "forward" is world +y = rig -y
    m = _yaw_matrix(90.0, RIG)
    out = to_rig(np.array([[10.0, 0.0, 0.0]]), m, RIG)
    np.testing.assert_allclose(out, [[0.0, -10.0, 0.0]], atol=1e-12)


def test_radar_polar_to_cartesian():
    radar = np.array([[10.0, np.radians(30), 0.0, -3.0], [5.0, 0.0, np.radians(90), 0.0]])
    xyz = radar_to_cartesian(radar)
    np.testing.assert_allclose(xyz[0], [10 * np.cos(np.radians(30)), 5.0, 0.0])
    np.testing.assert_allclose(xyz[1], [0.0, 0.0, 5.0], atol=1e-12)
    # positive azimuth is to the right, which is -y in the rig frame
    assert to_rig(xyz[:1], np.eye(4), np.zeros(3))[0, 1] < 0


def test_truth_box_corners_rotate():
    b = TruthBox(1, 0.0, 0.0, 90.0, 0.0, 0.0, 4.0, 2.0, (0.0, 0.0))
    c = b.corners()
    np.testing.assert_allclose(np.sort(c[:, 0]), [-1, -1, 1, 1], atol=1e-12)
    np.testing.assert_allclose(np.sort(c[:, 1]), [-2, -2, 2, 2], atol=1e-12)


def _write_run(folder, ticks=3):
    """One car 20 m ahead of the pole (world +x), lidar points on its roof."""
    (folder / "frames").mkdir(parents=True)
    (folder / "camera").mkdir()
    lidar_m = _yaw_matrix(0.0, RIG + [0, 0, 4.0])
    radar_m = _yaw_matrix(0.0, RIG + [0, 0, 4.0])
    car_world = RIG + [20.0, 0.0, 0.0]
    rows = []
    for k in range(ticks):
        t = round(0.05 * k, 6)
        roof = (
            car_world
            + [0.0, 0.0, 1.5]
            + np.array([[dx, dy, 0] for dx in (-1, 0, 1) for dy in (-0.5, 0.5)])
        )
        lidar_sensor = roof - (RIG + [0, 0, 4.0])
        lidar = np.column_stack([lidar_sensor, np.ones(len(roof))]).astype(np.float32)
        radar = np.array([[np.hypot(20.0, 3.0), 0.0, np.arctan2(-3.0, 20.0), -2.0]], np.float32)
        np.savez_compressed(
            folder / "frames" / f"{k:06d}.npz", t_s=np.float64(t), lidar=lidar, radar=radar
        )
        rows.append((t, 7, "vehicle.test", 20.0, 0.0, 5.0, 0.0, 0.0))
    (folder / "camera" / "000000.png").write_bytes(b"not really a png")
    with (folder / "truth.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s", "actor_id", "type_id", "x_m", "y_m", "vx_mps", "vy_mps", "yaw_deg"])
        w.writerows(rows)
    meta = {
        "rig_location_carla": RIG.tolist(),
        "camera_every": 2,
        "sensors": {
            "lidar": {"sensor_to_world": lidar_m.tolist()},
            "radar": {"sensor_to_world": radar_m.tolist()},
        },
        "vehicles": {"7": {"extent_m": [2.3, 1.0, 0.8], "box_center_m": [0.0, 0.0, 0.8]}},
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


@pytest.fixture
def run(tmp_path):
    return SensorRun(_write_run(tmp_path / "run"))


def test_run_loads_frames_and_camera(run):
    assert len(run) == 3
    f0, f1 = run.frame(0), run.frame(1)
    assert f0.t_s == 0.0 and f1.t_s == pytest.approx(0.05)
    assert f0.camera_path is not None and f1.camera_path is None
    assert f0.lidar.shape == (6, 4) and f0.radar.shape == (1, 4)


def test_lidar_points_land_inside_the_true_box(run):
    f = run.frame(1)
    pts = run.lidar_points(f)
    np.testing.assert_allclose(pts[:, 2], 1.5, atol=1e-5)  # roof height above the road
    (box,) = run.truth(f.t_s)
    lo, hi = box.corners().min(axis=0), box.corners().max(axis=0)
    assert np.all((pts[:, :2] >= lo) & (pts[:, :2] <= hi))


def test_radar_lands_on_the_car(run):
    p = run.radar_points(run.frame(0))
    np.testing.assert_allclose(p[0], [20.0, 0.0, 1.0], atol=1e-4)


def test_truth_lookup_picks_nearest_tick(run):
    assert run.truth(0.049)[0].actor_id == 7
    assert run.truth(0.049)[0].length == pytest.approx(4.6)


def test_missing_meta_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="meta.json"):
        SensorRun(tmp_path)
