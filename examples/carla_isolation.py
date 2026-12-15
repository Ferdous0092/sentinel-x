"""T10 on real CARLA motion: does C5 raise false alarms when cars turn and brake?

The synthetic tests use a constant-velocity truth, which is the easy case.
Real cars accelerate, so innovations also grow for reasons that have nothing
to do with clocks. This runs the recorded traffic with no fault and with a
+40 ms lidar clock fault from 10 s to 20 s, and counts the flags.

Run with the PROJECT venv from the repository root:

    python examples/carla_isolation.py data/carla/town10_seed1.csv
"""

import sys
from pathlib import Path

import numpy as np

from sentinel_x.carla_replay import replay
from sentinel_x.ekf import sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import ClockOffsetFault

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/carla/town10_seed1.csv")
if not path.exists():
    sys.exit(f"{path} not found. Record it first with scripts/carla_record.py (CARLA venv).")

Q = 1.0
LAG = 150_000_000
SEEDS = (1, 2, 3)
WINDOW = (10.0, 20.0)
SCENARIOS = {
    "no fault": (),
    "lidar clock +40 ms": (ClockOffsetFault("lidar", *WINDOW, offset=0.04),),
}
TRACKERS = {
    "B3+C1+B2": {"timestamp_cov": True, "adaptive_r": True},
    "B3+C1+B2+C5": {"timestamp_cov": True, "adaptive_r": True, "isolate_timing": True},
}

print(f"recording: {path.as_posix()}, sensor seeds {SEEDS}, fault window {WINDOW} s")
print(f"{'scenario':20s} {'tracker':13s} {'RMSE now':>9s} {'NEES':>5s}   flags")
for scenario, faults in SCENARIOS.items():
    for name, options in TRACKERS.items():
        rmse, nees, flags = [], [], {}
        for seed in SEEDS:
            result = replay(path, faults=faults, seed=seed)
            events, truth = from_simulation(result)
            specs = sensor_specs_from_config(result.config.sensors)
            tracker = FixedLagTracker(specs, Q, LAG, **options).run(
                events, oracle_association(truth)
            )
            grid = [seconds_to_ns(t) for t in np.arange(1.0, result.config.duration - 0.2, 0.01)]
            s = [
                score_current_time(tracker.tracks[i], result.truth[i], Q, grid)
                for i in tracker.tracks
            ]
            rmse.append(np.mean([x.pos_rmse for x in s]))
            nees.append(np.mean([x.mean_nees for x in s]))
            for t_ns, sid, _d, _sd, flagged in tracker.inner.clock_log:
                inside = WINDOW[0] + 1 <= t_ns / 1e9 < WINDOW[1]
                flags.setdefault((sid, inside), []).append(flagged)
        text = "  ".join(
            f"{sid} {'in' if inside else 'out'} {100 * np.mean(v):.0f}%"
            for (sid, inside), v in sorted(flags.items())
            if faults or not inside
        )
        print(f"{scenario:20s} {name:13s} {np.mean(rmse):7.3f} m {np.mean(nees):5.1f}   {text}")
print("'in' = share of updates flagged from 1 s after the fault starts to its end;")
print("'out' = share flagged outside that window (should be about 0 % for every sensor).")
