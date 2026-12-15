"""Replay a CARLA recording through the project's sensor models (T08).

``scripts/carla_record.py`` (run with the CARLA venv) records how real
autopilot traffic moved: positions and velocities every 20 ms. This module
turns that into the same kind of :class:`~sentinel_x.sim.SimulationResult`
the synthetic simulator produces, so every tracker, test and score works on
it unchanged.

What is real and what is not, stated plainly:

* REAL (from CARLA): how the vehicles move: accelerating, braking, turning,
  stopping at junctions. The trackers' constant-velocity model does NOT
  match this, unlike the synthetic data where it matches exactly.
* SYNTHETIC (from this project): the sensors. Detections are truth plus
  noise, latency, timestamp jitter and faults from :mod:`sentinel_x.sim`.
  There is no camera image, point cloud or detector in v0.1, and every
  sensor sees every vehicle at any range (no occlusion, no field of view).

The recording is resampled from 20 ms to the 1 ms physics grid by linear
interpolation. At urban speeds that adds at most a few millimetres of error,
far below the sensor noise.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sentinel_x.sim import (
    Fault,
    ScenarioConfig,
    SensorConfig,
    SimulationResult,
    TargetConfig,
    Trajectory,
    default_scenario,
    physics_grid,
    simulate_sensors,
)

COLUMNS = ("t_s", "actor_id", "type_id", "x_m", "y_m", "vx_mps", "vy_mps", "yaw_deg")


@dataclass(frozen=True)
class RecordedVehicle:
    actor_id: int
    type_id: str
    t: np.ndarray  # (N,) seconds from the first recorded tick
    states: np.ndarray  # (N, 4) px, py, vx, vy in the rig frame

    @property
    def mean_speed(self) -> float:
        return float(np.mean(np.hypot(self.states[:, 2], self.states[:, 3])))

    @property
    def median_range(self) -> float:
        return float(np.median(np.hypot(self.states[:, 0], self.states[:, 1])))


def load_recording(path: str | Path) -> dict[int, RecordedVehicle]:
    """Read a CSV written by ``scripts/carla_record.py``."""
    rows: dict[int, list[list[float]]] = {}
    types: dict[int, str] = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}, got {reader.fieldnames}")
        for r in reader:
            aid = int(r["actor_id"])
            types[aid] = r["type_id"]
            rows.setdefault(aid, []).append(
                [float(r[c]) for c in ("t_s", "x_m", "y_m", "vx_mps", "vy_mps")]
            )
    if not rows:
        raise ValueError(f"{path}: no data rows")
    vehicles = {}
    for aid, data in rows.items():
        a = np.array(sorted(data))
        if np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError(f"{path}: actor {aid} has repeated or unsorted timestamps")
        vehicles[aid] = RecordedVehicle(aid, types[aid], a[:, 0], a[:, 1:])
    return vehicles


def select_targets(
    vehicles: dict[int, RecordedVehicle], max_targets: int = 5, min_speed: float = 1.0
) -> list[int]:
    """The ``max_targets`` moving vehicles that stay closest to the rig.

    Parked or stuck cars (mean speed below ``min_speed`` m/s) are skipped:
    tracking an object that never moves says little about a tracker.
    """
    moving = [v for v in vehicles.values() if v.mean_speed >= min_speed]
    moving.sort(key=lambda v: (v.median_range, v.actor_id))
    return [v.actor_id for v in moving[:max_targets]]


def replay(
    path: str | Path,
    sensors: tuple[SensorConfig, ...] | None = None,
    faults: tuple[Fault, ...] = (),
    seed: int = 0,
    max_targets: int = 5,
    sim_dt: float = 0.001,
) -> SimulationResult:
    """Recorded CARLA motion + simulated sensors -> a SimulationResult.

    ``sensors`` defaults to the three sensors of
    :func:`~sentinel_x.sim.default_scenario`, mounted at the rig (origin).
    ``seed`` controls only the sensor noise, latency and jitter; the motion
    is fixed by the recording.
    """
    vehicles = load_recording(path)
    ids = select_targets(vehicles, max_targets)
    if not ids:
        raise ValueError(f"{path}: no moving vehicle found")
    t_end = min(vehicles[i].t[-1] for i in ids)
    t_start = max(vehicles[i].t[0] for i in ids)
    duration = float(np.floor((t_end - t_start) / sim_dt) * sim_dt)
    if duration <= 1.0:
        raise ValueError(f"{path}: less than 1 s of common recording")

    if sensors is None:
        sensors = default_scenario().sensors
    targets = []
    for i in ids:
        v = vehicles[i]
        s0 = np.array([np.interp(t_start, v.t, v.states[:, k]) for k in range(4)])
        targets.append(TargetConfig(i, tuple(float(x) for x in s0)))
    config = ScenarioConfig(
        duration=round(duration, 9),
        targets=tuple(targets),
        sensors=tuple(sensors),
        faults=tuple(faults),
        sim_dt=sim_dt,
        seed=seed,
    )
    grid = physics_grid(config)
    truth = {}
    for i in ids:
        v = vehicles[i]
        states = np.column_stack([np.interp(grid + t_start, v.t, v.states[:, k]) for k in range(4)])
        truth[i] = Trajectory(target_id=i, times=grid, states=states)
    return simulate_sensors(config, truth)
