"""Plot the scenario and the B1 EKF (T04).

Run from the repository root (needs the viz extra: pip install -e ".[dev,viz]"):

    python examples/plot_tracking.py

Left: true paths, sensor measurements and EKF estimates.
Right: position error of target 1 over time with the filter's own 2-sigma band.
Saves results/tracking.png (results/ is git-ignored).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.ekf import B1Tracker, sensor_specs_from_config
from sentinel_x.evaluation import score_track
from sentinel_x.events import from_simulation, ns_to_seconds
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import default_scenario, simulate

result = simulate(default_scenario(seed=1))
events, truth = from_simulation(result)
specs = sensor_specs_from_config(result.config.sensors)

fig, (ax, ax_err) = plt.subplots(2, 1, figsize=(12, 9), height_ratios=[1.2, 1])

# Raw measurements, converted to x/y so they can be drawn on one map.
colors = {"lidar": "tab:green", "camera": "tab:orange", "radar": "tab:purple"}
for sensor_id, spec in specs.items():
    pts = []
    for e in events:
        if e.sensor_id != sensor_id:
            continue
        if spec.model == "position":
            pts.append(e.z)
        else:  # range, bearing -> x, y
            r, b = e.z
            pts.append((spec.position[0] + r * np.cos(b), spec.position[1] + r * np.sin(b)))
    pts = np.array(pts)
    ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.25, color=colors[sensor_id], label=sensor_id)

for tid, traj in result.truth.items():
    ax.plot(traj.states[:, 0], traj.states[:, 1], "k-", lw=1)
    ax.annotate(
        f"target {tid} start",
        traj.states[0, :2],
        fontsize=9,
        xytext=(4, 6),
        textcoords="offset points",
    )

try:
    tracker = B1Tracker(specs, q=0.2).run(events, oracle_association(truth))
except NotImplementedError as exc:
    tracker = None
    print(f"EKF not finished yet ({exc}); plotting truth and measurements only.")

if tracker is not None:
    for tid, track in tracker.tracks.items():
        est = np.array([p.x for p in track.history])
        ax.plot(est[:, 0], est[:, 1], "r--", lw=1, label="EKF (B1)" if tid == 1 else None)
        s = score_track(track, result.truth[tid], truth)
        print(
            f"target {tid}: {s.n} updates, position RMSE {s.pos_rmse:.3f} m, "
            f"mean NEES {s.mean_nees:.2f} (ideal 4), mean NIS {s.mean_nis:.2f} (ideal 2)"
        )
    st = tracker.stats
    print(f"B1 used {st.updates} measurements and dropped {st.dropped_oosm} out-of-sequence ones")

    track = tracker.tracks[1]
    t = np.array([ns_to_seconds(p.t_ns) for p in track.history])
    err = np.array(
        [
            p.x[0]
            - result.truth[1].state_at(ns_to_seconds(truth[p.event_key].true_capture_time_ns))[0]
            for p in track.history
        ]
    )
    sigma = np.array([np.sqrt(p.P[0, 0]) for p in track.history])
    ax_err.fill_between(t, -2 * sigma, 2 * sigma, color="tab:blue", alpha=0.2, label="filter ±2σ")
    ax_err.plot(t, err, "r-", lw=0.8, label="actual error")
    ax_err.set_ylim(-1.5, 1.5)
    ax_err.legend(loc="upper right")
ax_err.set(
    xlabel="time (s)", ylabel="x error (m)", title="Target 1: error vs. filter's own uncertainty"
)
ax_err.grid(alpha=0.3)

ax.set(xlabel="x (m)", ylabel="y (m)", title="Truth (black), sensors (dots), EKF (red)")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", markerscale=4)
fig.tight_layout()

out = Path("results") / "tracking.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
print(f"saved {out.as_posix()}")
plt.show()
