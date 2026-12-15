"""B1 vs B3: how long should the fusion node wait for late messages? (T05)

Run from the repository root (needs the viz extra):

    python examples/compare_lag.py

For each buffer lag, B3 is scored on "where is each target NOW" every 10 ms
(predicting its newest available belief forward). Prints a table and saves
results/lag_tradeoff.png (results/ is git-ignored).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sentinel_x.ekf import B1Tracker, sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import default_scenario, simulate

Q = 0.2
SEEDS = (1, 2, 3)
LAGS_MS = (0, 25, 50, 75, 100, 125, 150, 200, 300)
grid = [seconds_to_ns(t) for t in np.arange(1.0, 20.0, 0.01)]


def evaluate(make_tracker):
    rmse, used, stale = [], [], []
    for seed in SEEDS:
        result = simulate(default_scenario(seed=seed))
        events, truth = from_simulation(result)
        tracker = make_tracker(sensor_specs_from_config(result.config.sensors)).run(
            events, oracle_association(truth)
        )
        scores = [
            score_current_time(tracker.tracks[i], result.truth[i], Q, grid) for i in tracker.tracks
        ]
        rmse.append(np.mean([s.pos_rmse for s in scores]))
        stale.append(np.mean([s.mean_staleness_ms for s in scores]))
        used.append(tracker.stats.updates / len(events))
    return float(np.mean(rmse)), float(np.mean(used)), float(np.mean(stale))


b1 = evaluate(lambda specs: B1Tracker(specs, Q))
rows = [
    (lag, *evaluate(lambda specs, lag=lag: FixedLagTracker(specs, Q, lag * 1_000_000)))
    for lag in LAGS_MS
]

print(f"seeds {SEEDS}, current-time position RMSE every 10 ms")
print("tracker      data used   staleness   RMSE now")
print(f"B1           {b1[1]:8.0%}   {b1[2]:6.0f} ms   {b1[0]:.3f} m")
for lag, rmse, used, stale in rows:
    print(f"B3 {lag:3d} ms    {used:8.0%}   {stale:6.0f} ms   {rmse:.3f} m")
best = min(rows, key=lambda r: r[1])
print(f"best lag: {best[0]} ms, {100 * (1 - best[1] / b1[0]):.0f} % lower error than B1")

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label="B3 fixed-lag buffer")
ax.axhline(b1[0], color="tab:red", ls="--", label="B1 (drop late messages)")
ax.set(
    xlabel="buffer lag (ms)",
    ylabel="position error NOW, RMSE (m)",
    title="Waiting for late messages: more data vs. older information",
)
ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(
    [r[0] for r in rows], [100 * r[2] for r in rows], "s:", color="gray", label="data used (%)"
)
ax2.set_ylabel("measurements used (%)")
ax2.set_ylim(0, 105)
lines = ax.get_legend_handles_labels()
lines2 = ax2.get_legend_handles_labels()
ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="center right")
fig.tight_layout()

out = Path("results") / "lag_tradeoff.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
print(f"saved {out.as_posix()}")
plt.show()
