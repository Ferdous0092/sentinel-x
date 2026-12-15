"""Synthetic data for timing-aware tracking.

The simulator answers one question: *what would a fusion node receive* from a
set of sensors watching moving objects, when those sensors are noisy, slow,
jittery and sometimes wrong about what time it is?

Public entry points:

* :func:`simulate` runs a :class:`ScenarioConfig` and returns a
  :class:`SimulationResult` (ground truth + measurements in arrival order).
* :func:`default_scenario` builds a ready-made three-sensor, three-target
  scenario to start from.
* :func:`out_of_sequence_mask` flags measurements that arrive after a newer
  one has already been processed.
"""

from sentinel_x.sim.faults import ClockOffsetFault, Fault, NoiseDegradationFault
from sentinel_x.sim.scenario import (
    ScenarioConfig,
    SimulationResult,
    default_scenario,
    out_of_sequence_mask,
    physics_grid,
    simulate,
    simulate_sensors,
    with_timestamp_jitter,
)
from sentinel_x.sim.sensors import Measurement, SensorConfig
from sentinel_x.sim.trajectory import TargetConfig, Trajectory, simulate_trajectory

__all__ = [
    "ClockOffsetFault",
    "Fault",
    "Measurement",
    "NoiseDegradationFault",
    "ScenarioConfig",
    "SensorConfig",
    "SimulationResult",
    "TargetConfig",
    "Trajectory",
    "default_scenario",
    "out_of_sequence_mask",
    "physics_grid",
    "simulate",
    "simulate_sensors",
    "simulate_trajectory",
    "with_timestamp_jitter",
]
