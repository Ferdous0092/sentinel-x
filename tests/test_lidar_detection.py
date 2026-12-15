"""Tests for lidar car detection (T12) on small hand-made point clouds."""

import numpy as np
import pytest

from sentinel_x.lidar_detection import (
    LidarBackground,
    LidarDetectorConfig,
    detect_cars,
    estimate_ground_z,
    fit_box,
    grid_clusters,
)


def _car(cx, cy, yaw_deg, rng, length=4.6, width=1.9, height=1.5, n=300):
    """Points on the roof and sides of a car (a box), rig frame."""
    u = rng.uniform(-length / 2, length / 2, n)
    v = rng.uniform(-width / 2, width / 2, n)
    z = rng.uniform(0.4, height, n)
    side = rng.integers(0, 3, n)  # 0 roof, 1 left side, 2 right side
    v = np.where(side == 1, width / 2, np.where(side == 2, -width / 2, v))
    z = np.where(side == 0, height, z)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.column_stack([cx + c * u - s * v, cy + s * u + c * v, z])


def _scene(rng):
    ground = np.column_stack(
        [rng.uniform(-40, 40, 3000), rng.uniform(-40, 40, 3000), np.zeros(3000)]
    )
    wall = np.column_stack(
        [np.linspace(-20, 20, 400), np.full(400, 25.0), rng.uniform(0.3, 2.4, 400)]
    )
    pole = np.column_stack(
        [rng.normal(5, 0.05, 50), rng.normal(-8, 0.05, 50), rng.uniform(0.3, 2.4, 50)]
    )
    cars = np.vstack([_car(15, 3, 0, rng), _car(-10, -12, 60, rng)])
    return np.vstack([ground, wall, pole, cars])


def test_grid_clusters_separates_and_joins():
    xy = np.array([[0.0, 0.0], [0.3, 0.2], [0.9, 0.7], [5.0, 5.0], [5.2, 5.1]])
    labels = grid_clusters(xy, cell=0.5)
    assert labels[0] == labels[1] == labels[2]  # diagonal neighbours join
    assert labels[3] == labels[4] != labels[0]
    assert set(labels) == {0, 1}
    assert len(grid_clusters(np.zeros((0, 2)), 0.5)) == 0


def test_grid_clusters_long_chain_is_one_object():
    xy = np.column_stack([np.linspace(0, 50, 500), np.zeros(500)])
    assert len(set(grid_clusters(xy, 0.5))) == 1


def test_fit_box_recovers_size_and_direction():
    rng = np.random.default_rng(0)
    pts = _car(3.0, -2.0, 30.0, rng, n=2000)
    cx, cy, length, width, yaw = fit_box(pts[:, :2])
    assert (cx, cy) == pytest.approx((3.0, -2.0), abs=0.1)
    assert length == pytest.approx(4.6, abs=0.1)
    assert width == pytest.approx(1.9, abs=0.1)
    assert yaw == pytest.approx(30.0, abs=2.0)


def test_detects_cars_and_rejects_ground_wall_and_pole():
    rng = np.random.default_rng(1)
    dets = detect_cars(_scene(rng))
    found = sorted((round(d.x), round(d.y)) for d in dets)
    assert found == [(-10, -12), (15, 3)]
    for d in dets:
        assert 4.0 < d.length < 5.0 and d.n_points >= 100


def test_range_and_height_limits():
    rng = np.random.default_rng(2)
    far = _car(70.0, 0.0, 0.0, rng)
    assert detect_cars(far) == []  # beyond r_max = 60 m
    flat = _car(10.0, 0.0, 0.0, rng, height=0.6)
    assert detect_cars(flat) == []  # nothing above min_height: not a car
    assert detect_cars(far, LidarDetectorConfig(r_max=80.0))


def _static(rng):
    """Wall and pole only: the empty street."""
    wall = np.column_stack(
        [rng.uniform(-20, 20, 800), rng.normal(25.0, 0.03, 800), rng.uniform(0.3, 2.4, 800)]
    )
    pole = np.column_stack(
        [rng.normal(5, 0.05, 50), rng.normal(-8, 0.05, 50), rng.uniform(0.3, 2.4, 50)]
    )
    return np.vstack([wall, pole])


def test_background_frees_a_car_parked_against_a_wall():
    rng = np.random.default_rng(3)
    c = LidarDetectorConfig(background_cell=0.5)  # a 1 m mask would eat the car's far side
    bg = LidarBackground.build((_static(rng) for _ in range(10)), c)
    car = _car(0.0, 23.6, 0.0, rng)  # 0.45 m from the wall: one blob without background
    scene = np.vstack([_static(rng), car])
    assert detect_cars(scene, c) == []  # car + wall is too long to be a car
    dets = detect_cars(scene, c, background=bg)
    assert len(dets) == 1
    assert (dets[0].x, dets[0].y) == pytest.approx((0.0, 23.6), abs=0.5)
    assert detect_cars(_static(rng), c, background=bg) == []


def test_background_cell_defaults_to_the_cluster_cell():
    rng = np.random.default_rng(5)
    frames = [_static(rng) for _ in range(3)]
    assert LidarBackground.build(iter(frames), LidarDetectorConfig(cell=1.0)).cell == 1.0
    fine = LidarDetectorConfig(cell=1.0, background_cell=0.5)
    assert LidarBackground.build(iter(frames), fine).cell == 0.5


def test_background_needs_frames_and_ignores_rare_points():
    with pytest.raises(ValueError):
        LidarBackground.build([])
    rng = np.random.default_rng(4)
    frames = [_static(rng) for _ in range(9)] + [_car(10.0, 0.0, 0.0, rng)]
    bg = LidarBackground.build(frames)  # the car is in 1 of 10 frames: not background
    assert not bg.contains(_car(10.0, 0.0, 0.0, rng)).any()
    assert bg.contains(_static(rng)).mean() > 0.99


def test_ground_z_shifts_every_height_limit():
    # the same scene seen from a rig whose origin is 0.6 m above the road
    rng = np.random.default_rng(3)
    car = _car(10.0, 0.0, 0.0, rng, height=1.2)
    lowered = car - [0.0, 0.0, 0.6]
    assert detect_cars(car)
    assert detect_cars(lowered) == []  # looks only 0.6 m tall: rejected
    found = detect_cars(lowered, LidarDetectorConfig(ground_z=-0.6))
    assert len(found) == 1
    assert found[0].z_top == pytest.approx(detect_cars(car)[0].z_top)


def test_estimate_ground_z_finds_the_road():
    rng = np.random.default_rng(4)
    frames = []
    for _ in range(5):
        road = np.column_stack(
            [rng.uniform(-30, 30, 3000), rng.uniform(-30, 30, 3000), rng.normal(-0.6, 0.02, 3000)]
        )
        frames.append(np.vstack([road, _static(rng)]))
    assert estimate_ground_z(frames) == pytest.approx(-0.6, abs=0.05)
    with pytest.raises(ValueError):
        estimate_ground_z([np.zeros((0, 3))])
