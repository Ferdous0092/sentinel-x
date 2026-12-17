"""C1 vs B3 vs B3+kappa under timestamp jitter (T06).

Run from the repository root (needs the viz extra; takes about a minute):

    python examples/compare_jitter.py

Targets move 3x faster than in the default scenario and every sensor's
timestamp gets Gaussian jitter of the given size. All trackers use the B3
buffer (150 ms). Scored on current-time position RMSE and NEES (ideal 4).
Saves results/jitter.png (results/ is git-ignored).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter

from sentinel_x.ekf import sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import default_scenario, simulate, with_timestamp_jitter

Q = 0.2
LAG_NS = 150_000_000
SEEDS = (1, 2, 3)
SPEED = 3.0
JITTERS_MS = (0, 10, 20, 30, 40, 50)
TRACKERS = {
    "B3": {},
    "B3 + kappa 2": {"r_scale": 2.0},
    "B3 + kappa 4": {"r_scale": 4.0},
    "B3 + C1": {"timestamp_cov": True},
}
grid = [seconds_to_ns(t) for t in np.arange(1.0, 20.0, 0.01)]

table = {name: [] for name in TRACKERS}
for jitter in JITTERS_MS:
    runs = []
    for seed in SEEDS:
        result = simulate(with_timestamp_jitter(default_scenario(seed=seed), jitter / 1000, SPEED))
        events, truth = from_simulation(result)
        runs.append((result, events, truth, sensor_specs_from_config(result.config.sensors)))
    for name, options in TRACKERS.items():
        rmse, nees = [], []
        for result, events, truth, specs in runs:
            tracker = FixedLagTracker(specs, Q, LAG_NS, **options).run(
                events, oracle_association(truth)
            )
            scores = [
                score_current_time(tracker.tracks[i], result.truth[i], Q, grid)
                for i in tracker.tracks
            ]
            rmse.append(np.mean([s.pos_rmse for s in scores]))
            nees.append(np.mean([s.mean_nees for s in scores]))
        table[name].append((float(np.mean(rmse)), float(np.mean(nees))))

print(f"seeds {SEEDS}, targets x{SPEED} speed, B3 lag 150 ms, current-time scores")
print("jitter   " + "".join(f"{name:>22}" for name in TRACKERS))
for i, jitter in enumerate(JITTERS_MS):
    cells = "".join(f"{table[n][i][0]:>11.3f} m NEES{table[n][i][1]:>5.1f}" for n in TRACKERS)
    print(f"{jitter:3d} ms  {cells}")
b3, c1 = table["B3"][-1][0], table["B3 + C1"][-1][0]
best_k = min(table["B3 + kappa 2"][-1][0], table["B3 + kappa 4"][-1][0])
print(
    f"at {JITTERS_MS[-1]} ms: C1 is {100 * (1 - c1 / b3):.0f} % better than B3 "
    f"and {100 * (1 - c1 / best_k):.0f} % better than the best kappa"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
for name in TRACKERS:
    ax1.plot(JITTERS_MS, [r for r, _ in table[name]], "o-", label=name)
    ax2.plot(JITTERS_MS, [n for _, n in table[name]], "o-", label=name)
ax1.set(
    xlabel="timestamp jitter, 1 sigma (ms)",
    ylabel="current-time position error, RMSE (m)",
    title="Accuracy",
)
ax2.axhline(4.0, color="black", ls=":", lw=1, label="ideal (4)")
ax2.set(
    xlabel="timestamp jitter, 1 sigma (ms)",
    ylabel="mean NEES",
    yscale="log",
    title="Filter consistency, NEES (below ideal = too cautious)",
)
ax2.set_yticks([3, 4, 6, 10, 20])
ax2.yaxis.set_major_formatter(ScalarFormatter())
ax2.yaxis.set_minor_formatter(NullFormatter())
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("C1: treating timestamp uncertainty as measurement noise")
fig.tight_layout()

out = Path("results") / "jitter.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
print(f"saved {out.as_posix()}")
plt.show()
