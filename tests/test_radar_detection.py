"""Tests for the Doppler-based radar detector (T15)."""

import numpy as np

from sentinel_x.radar_detection import RadarDetectorConfig, cluster, detect_moving


def test_static_returns_are_removed():
    rng = np.random.default_rng(0)
    road = np.column_stack([rng.uniform(10, 50, 200), rng.uniform(-10, 10, 200), np.full(200, 0.5)])
    assert detect_moving(road, np.zeros(200)) == []


def test_one_moving_car_gives_one_detection():
    car = np.array([[30.0, 2.0, 1.0], [30.5, 2.3, 0.8], [29.6, 1.8, 1.2]])
    road = np.array([[20.0, 0.0, 0.5], [25.0, -3.0, 0.5]])
    pts = np.vstack([car, road])
    v = np.array([-8.0, -8.2, -7.9, 0.0, 0.0])
    (det,) = detect_moving(pts, v)
    assert det.n_returns == 3
    assert det.x == np.mean(car[:, 0]) and det.v == -8.0


def test_two_cars_side_by_side_are_split_by_speed():
    pts = np.array([[30.0, 0.0, 1.0], [30.0, 1.5, 1.0]])  # 1.5 m apart: one group by distance
    same = detect_moving(pts, np.array([5.0, 5.3]))
    opposite = detect_moving(pts, np.array([5.0, -6.0]))  # oncoming car next to it
    assert len(same) == 1 and len(opposite) == 2


def test_range_and_height_limits():
    pts = np.array([[70.0, 0.0, 1.0], [30.0, 0.0, -0.5], [30.0, 5.0, 1.0]])
    config = RadarDetectorConfig(ground_z=-0.6)  # z -0.5 is only 0.1 m above this road
    dets = detect_moving(pts, np.array([5.0, 5.0, 5.0]), config)
    assert [(d.x, d.y) for d in dets] == [(30.0, 5.0)]


def test_cluster_chains_neighbours():
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [20.0, 0.0]])
    labels = cluster(xy, np.zeros(4), eps=2.5, dv=1.0)
    assert labels[0] == labels[1] == labels[2] != labels[3]
    assert len(cluster(np.zeros((0, 2)), np.zeros(0), 1.0, 1.0)) == 0
