"""Scenarios: put targets, sensors and faults together and run them.

Typical use::

    from sentinel_x.sim import default_scenario, simulate

    result = simulate(default_scenario(seed=1))
    for m in result.measurements:          # already in arrival order
        tracker.process(m)                 # (the tracker comes later)
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace

import numpy as np

from sentinel_x.sim.faults import Fault
from sentinel_x.sim.sensors import Measurement, SensorConfig, generate_measurements
from sentinel_x.sim.trajectory import TargetConfig, Trajectory, simulate_trajectory


@dataclass(frozen=True)
class ScenarioConfig:
    """Everything needed to reproduce one simulation run.

    Attributes:
        duration: Length of the run in seconds (captures happen in [0, duration]).
        targets: The moving objects.
        sensors: The sensors watching them. Every sensor sees every target.
        faults: Clock and noise faults to inject.
        sim_dt: Physics step (s). Ground truth exists on this grid, and true
            capture times are snapped to it (a 30 Hz camera then captures at
            0.033, 0.067, 0.100, ... s). 1 ms is far below every sensor
            period and below the latencies we study, while timestamps,
            latencies and clock offsets stay continuous.
        eval_dt: Spacing of the evaluation grid on which filters will be
            scored. Must be a whole multiple of ``sim_dt``.
        seed: Master random seed. Same config + same seed = identical output.
    """

    duration: float
    targets: tuple[TargetConfig, ...]
    sensors: tuple[SensorConfig, ...]
    faults: tuple[Fault, ...] = ()
    sim_dt: float = 0.001
    eval_dt: float = 0.01
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.duration, self.sim_dt, self.eval_dt) <= 0:
            raise ValueError("duration, sim_dt and eval_dt must be > 0")
        ratio = self.eval_dt / self.sim_dt
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError("eval_dt must be a whole multiple of sim_dt")
        for s in self.sensors:
            if s.rate_hz * self.sim_dt > 0.5:
                raise ValueError(f"sensor {s.sensor_id!r} is too fast for sim_dt={self.sim_dt}")
        for kind, ids in (
            ("target", [t.target_id for t in self.targets]),
            ("sensor", [s.sensor_id for s in self.sensors]),
        ):
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {kind} ids: {ids}")
        known = {s.sensor_id for s in self.sensors}
        for f in self.faults:
            if f.sensor_id not in known:
                raise ValueError(f"fault refers to unknown sensor {f.sensor_id!r}")


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """Output of :func:`simulate`.

    Attributes:
        config: The config that produced this result.
        truth: Ground-truth trajectory per target id.
        eval_times: The evaluation grid (0, eval_dt, 2*eval_dt, ...).
        measurements: All measurements sorted by arrival time, i.e. the exact
            order in which the fusion node receives them.
    """

    config: ScenarioConfig
    truth: dict[int, Trajectory]
    eval_times: np.ndarray
    measurements: tuple[Measurement, ...] = field(default_factory=tuple)

    def by_sensor(self, sensor_id: str) -> list[Measurement]:
        """Measurements of one sensor, still in arrival order."""
        return [m for m in self.measurements if m.sensor_id == sensor_id]


def _rng(seed: int, *keys: int | str) -> np.random.Generator:
    """Independent random stream for one component of the simulation.

    Each target and each (sensor, target) pair gets its own stream derived
    from the master seed and its name. So adding a sensor, or changing one
    sensor's settings, leaves every other stream untouched, and experiments
    differ only in what was actually changed.

    zlib.crc32 is used instead of Python's ``hash()`` because ``hash()`` of a
    string changes between interpreter runs.
    """
    entropy = [seed] + [k if isinstance(k, int) else zlib.crc32(k.encode()) for k in keys]
    return np.random.default_rng(entropy)


def simulate(config: ScenarioConfig) -> SimulationResult:
    """Run a scenario.

    Steps:
      1. Build the physics grid and simulate each target's trajectory on it.
      2. Snap each sensor's capture times onto the grid.
      3. Let each sensor measure each target, applying noise, latency,
         timestamp errors and faults.
      4. Sort all measurements by arrival time.
    """
    grid = physics_grid(config)
    truth = {
        t.target_id: simulate_trajectory(t, grid, _rng(config.seed, "target", t.target_id))
        for t in config.targets
    }
    return simulate_sensors(config, truth)


def physics_grid(config: ScenarioConfig) -> np.ndarray:
    """The truth time grid 0, sim_dt, 2*sim_dt, ... up to ``duration``."""
    n_grid = int(np.floor(config.duration / config.sim_dt + 1e-9)) + 1
    return np.round(np.arange(n_grid) * config.sim_dt, 9)


def simulate_sensors(config: ScenarioConfig, truth: dict[int, Trajectory]) -> SimulationResult:
    """Steps 2 to 4 of :func:`simulate` for truth that already exists.

    This is how recorded trajectories (e.g. from CARLA, T08) go through
    exactly the same sensor, latency, timestamp and fault models as the
    synthetic ones. Every trajectory must be sampled on
    :func:`physics_grid` of ``config``.
    """
    grid = physics_grid(config)
    n_grid = len(grid)
    for tid, traj in truth.items():
        if len(traj.times) != n_grid or not np.allclose(traj.times, grid, atol=1e-9):
            raise ValueError(f"trajectory {tid} is not sampled on the physics grid")
    step = round(config.eval_dt / config.sim_dt)
    eval_times = grid[::step]

    capture = {}
    for s in config.sensors:
        idx = np.round(s.capture_times(config.duration) / config.sim_dt).astype(int)
        capture[s.sensor_id] = grid[idx[idx < n_grid]]

    measurements: list[Measurement] = []
    for sensor in config.sensors:
        for target_id, traj in truth.items():
            rng = _rng(config.seed, "sensor", sensor.sensor_id, target_id)
            measurements.extend(
                generate_measurements(sensor, traj, capture[sensor.sensor_id], config.faults, rng)
            )

    # Sort by arrival. Ties (same arrival instant) are broken by timestamp,
    # then sensor and target id, so the order is fully deterministic.
    measurements.sort(key=lambda m: (m.t_arrival, m.t_stamp, m.sensor_id, m.target_id))
    return SimulationResult(
        config=config, truth=truth, eval_times=eval_times, measurements=tuple(measurements)
    )


def out_of_sequence_mask(measurements: tuple[Measurement, ...] | list[Measurement]) -> np.ndarray:
    """Boolean array: True where a measurement is out of sequence (OOSM).

    A measurement is out of sequence if, for the same target, a measurement
    with a *later timestamp* has already arrived. A filter that has already
    moved its estimate to that later time must then go back in time to use
    this one, or throw it away.

    Uses ``t_stamp`` (what the fusion node can see), not the hidden true time.
    So a clock fault can create OOSMs, or hide real ones.
    """
    latest: dict[int, float] = {}
    mask = np.zeros(len(measurements), dtype=bool)
    for i, m in enumerate(measurements):
        newest = latest.get(m.target_id, -np.inf)
        if m.t_stamp < newest:
            mask[i] = True
        else:
            latest[m.target_id] = m.t_stamp
    return mask


def default_scenario(
    seed: int = 0, duration: float = 20.0, faults: tuple[Fault, ...] = ()
) -> ScenarioConfig:
    """A three-sensor, three-target scenario with plausible automotive numbers.

    The numbers are order-of-magnitude choices, not datasheet values:

    * ``lidar``: 10 Hz, position, 0.15 m noise, ~60 ms delay.
    * ``radar``: 20 Hz, range/bearing, 0.3 m and 0.01 rad (0.6 deg), ~25 ms
      delay, mounted 2 m ahead of the origin.
    * ``camera``: 30 Hz, position from a detector projected to the ground,
      0.5 m noise (monocular depth is poor), ~100 ms delay (detector
      inference). Real camera error is much larger along the viewing ray
      than across it; isotropic noise is a v0.1 simplification.

    The camera's long delay next to the fast radar is what produces
    out-of-sequence measurements.
    """
    sensors = (
        SensorConfig(
            sensor_id="lidar",
            model="position",
            rate_hz=10.0,
            noise_std=(0.15, 0.15),
            latency_min=0.05,
            latency_jitter=0.01,
            timestamp_jitter_std=0.001,
        ),
        SensorConfig(
            sensor_id="radar",
            model="range_bearing",
            rate_hz=20.0,
            noise_std=(0.3, 0.01),
            position=(2.0, 0.0),
            phase=0.013,
            latency_min=0.02,
            latency_jitter=0.005,
            timestamp_jitter_std=0.0005,
        ),
        SensorConfig(
            sensor_id="camera",
            model="position",
            rate_hz=30.0,
            noise_std=(0.5, 0.5),
            phase=0.007,
            latency_min=0.08,
            latency_jitter=0.02,
            timestamp_jitter_std=0.002,
        ),
    )
    targets = (
        TargetConfig(1, (20.0, 5.0, 8.0, 0.0)),
        TargetConfig(2, (60.0, -8.0, -2.0, 0.0)),
        TargetConfig(3, (10.0, 10.0, 3.0, -2.0)),
    )
    return ScenarioConfig(
        duration=duration, targets=targets, sensors=sensors, faults=faults, seed=seed
    )


def with_timestamp_jitter(
    config: ScenarioConfig, jitter_std: float, speed_factor: float = 1.0
) -> ScenarioConfig:
    """Copy of ``config`` with every sensor's timestamp jitter set to
    ``jitter_std`` seconds and every target's initial velocity multiplied by
    ``speed_factor``.

    Used by the C1 experiment (T06): timestamp errors only matter when
    error x speed is comparable to the sensor noise, e.g. 30 ms at 24 m/s is
    0.7 m, more than the camera's 0.5 m noise. The default scenario's 0.5 to
    2 ms jitter is far too small to show anything.
    """
    if jitter_std < 0 or speed_factor <= 0:
        raise ValueError("jitter_std must be >= 0 and speed_factor > 0")
    sensors = tuple(replace(s, timestamp_jitter_std=jitter_std) for s in config.sensors)
    targets = tuple(
        replace(
            t,
            initial_state=(
                t.initial_state[0],
                t.initial_state[1],
                t.initial_state[2] * speed_factor,
                t.initial_state[3] * speed_factor,
            ),
        )
        for t in config.targets
    )
    return replace(config, sensors=sensors, targets=targets)
