"""Track recorded CARLA traffic with B1, B3 and B3+C1+B2 (T08).

First record traffic with the CARLA venv (see scripts/carla_record.py), then
run this with the PROJECT venv from the repository root:

    python examples/carla_tracking.py data/carla/town10_seed1.csv

Motion is real CARLA autopilot driving; sensors are this project's models
(see sentinel_x.carla_replay for exactly what is real and what is not).
Saves results/carla_tracking.png (results/ is git-ignored).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.carla_replay import replay
from sentinel_x.ekf import B1Tracker, sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, ns_to_seconds, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/carla/town10_seed1.csv")
if not path.exists():
    sys.exit(f"{path} not found. Record it first with scripts/carla_record.py (CARLA venv).")

Q = 1.0  # real cars accelerate and turn; the synthetic 0.2 is too optimistic here
LAG = 150_000_000
SEEDS = (1, 2, 3)  # sensor-noise seeds; the motion is the same recording every time
TRACKERS = {
    "B1": lambda specs: B1Tracker(specs, Q),
    "B3": lambda specs: FixedLagTracker(specs, Q, LAG),
    "B3+C1+B2": lambda specs: FixedLagTracker(specs, Q, LAG, timestamp_cov=True, adaptive_r=True),
}

scores = {name: [] for name in TRACKERS}
keep = {}
for seed in SEEDS:
    result = replay(path, seed=seed)
    events, truth = from_simulation(result)
    specs = sensor_specs_from_config(result.config.sensors)
    grid = [seconds_to_ns(t) for t in np.arange(1.0, result.config.duration - 0.2, 0.01)]
    for name, make in TRACKERS.items():
        tracker = make(specs).run(events, oracle_association(truth))
        s = [
            score_current_time(tracker.tracks[i], result.truth[i], Q, grid) for i in tracker.tracks
        ]
        scores[name].append((np.mean([x.pos_rmse for x in s]), np.mean([x.mean_nees for x in s])))
        if seed == SEEDS[0]:
            keep[name] = (result, truth, tracker)

result0 = keep["B1"][0]
print(
    f"recording: {path.as_posix()}, {result0.config.duration:.1f} s, "
    f"{len(result0.truth)} vehicles tracked, sensor seeds {SEEDS}"
)
for tid, traj in result0.truth.items():
    speed = np.hypot(traj.states[:, 2], traj.states[:, 3])
    print(f"  vehicle {tid}: mean speed {speed.mean():.1f} m/s, max {speed.max():.1f} m/s")
print("tracker       RMSE now    NEES (ideal 4)")
for name, rows in scores.items():
    print(
        f"{name:12s}  {np.mean([r[0] for r in rows]):.3f} m    {np.mean([r[1] for r in rows]):.1f}"
    )

fig, (ax, ax_err) = plt.subplots(2, 1, figsize=(11, 10), height_ratios=[1.3, 1])
for tid, traj in result0.truth.items():
    ax.plot(traj.states[:, 0], traj.states[:, 1], "k-", lw=1)
    ax.annotate(f"{tid}", traj.states[0, :2], fontsize=8)
_, _, best = keep["B3+C1+B2"]
for tid, track in best.tracks.items():
    est = np.array([p.x for p in track.history])
    ax.plot(
        est[:, 0],
        est[:, 1],
        "r--",
        lw=1,
        label="B3+C1+B2" if tid == next(iter(best.tracks)) else None,
    )
ax.plot(0, 0, "b^", ms=10, label="sensor rig")
ax.set(xlabel="x (m)", ylabel="y (m)", title="CARLA traffic (black) and tracker estimates (red)")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.legend(loc="best")

tid0 = next(iter(result0.truth))
for name, (result, truth, tracker) in keep.items():
    track = tracker.tracks[tid0]
    t = np.array([ns_to_seconds(p.t_ns) for p in track.history])
    err = [
        np.hypot(
            *(
                p.x[:2]
                - result.truth[tid0].state_at(
                    ns_to_seconds(truth[p.event_key].true_capture_time_ns)
                )[:2]
            )
        )
        for p in track.history
    ]
    ax_err.plot(t, err, lw=0.8, label=name)
ax_err.set(xlabel="time (s)", ylabel="position error (m)", title=f"Vehicle {tid0}: error over time")
ax_err.grid(alpha=0.3)
ax_err.legend()
fig.tight_layout()

out = Path("results") / "carla_tracking.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
print(f"saved {out.as_posix()}")
plt.show()
