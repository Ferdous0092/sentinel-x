"""T10: can the tracker tell a wrong clock from a noisy sensor? (H5 / C5)

Run from the repository root (about two minutes, no plot):

    python examples/isolate_faults.py

Same setup as the T07 pilot (5 paired seeds, targets x2 speed, 20 ms
timestamp jitter, B3 lag 150 ms, faults from 5 s to 15 s), with more fault
types. Compares B3+C1+B2 (best tracker so far) with B3+C1+B2+C5, where C5
estimates each sensor's clock offset and corrects a flagged sensor.

Writes two committed files:

    docs/results/t10-isolation.md
    docs/results/t10-isolation-manifest.json
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import sentinel_x
from sentinel_x.ekf import sensor_specs_from_config
from sentinel_x.evaluation import score_current_time
from sentinel_x.events import from_simulation, seconds_to_ns
from sentinel_x.fixed_lag import FixedLagTracker
from sentinel_x.oracle import oracle_association
from sentinel_x.sim import (
    ClockOffsetFault,
    NoiseDegradationFault,
    default_scenario,
    simulate,
    with_timestamp_jitter,
)

SEEDS = (1, 2, 3, 4, 5)
Q = 0.2
LAG_MS = 150
JITTER_S = 0.02
SPEED = 2.0
WINDOW = (5.0, 15.0)
SETTLE_S = 1.0  # detection is scored from 1 s after the fault starts
SENSORS = ("camera", "lidar", "radar")
CAM_NOISE = NoiseDegradationFault("camera", *WINDOW, noise_scale=4.0)
# scenario -> (faults, the sensor whose clock is wrong or None)
SCENARIOS = {
    "clean": ((), None),
    "camera noise x4": ((CAM_NOISE,), None),
    "lidar clock +40 ms": ((ClockOffsetFault("lidar", *WINDOW, offset=0.04),), "lidar"),
    "lidar clock -40 ms": ((ClockOffsetFault("lidar", *WINDOW, offset=-0.04),), "lidar"),
    "lidar drift 0 to 50 ms": (
        (ClockOffsetFault("lidar", *WINDOW, drift_rate=0.005),),
        "lidar",
    ),
    "radar clock +40 ms": ((ClockOffsetFault("radar", *WINDOW, offset=0.04),), "radar"),
    "camera clock +40 ms": ((ClockOffsetFault("camera", *WINDOW, offset=0.04),), "camera"),
    "camera noise + lidar clock": (
        (CAM_NOISE, ClockOffsetFault("lidar", *WINDOW, offset=0.04)),
        "lidar",
    ),
}
TRACKERS = {
    "B3+C1+B2": {"timestamp_cov": True, "adaptive_r": True},
    "B3+C1+B2+C5": {"timestamp_cov": True, "adaptive_r": True, "isolate_timing": True},
}
grid = [seconds_to_ns(t) for t in np.arange(1.0, 20.0, 0.01)]

# Record the code version BEFORE writing any output, so the new result files
# themselves do not make the working tree look modified.
try:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True
        ).stdout.strip()
    )
except (OSError, subprocess.CalledProcessError):
    commit, dirty = "unknown", True


def run_one(faults, seed, options):
    config = with_timestamp_jitter(default_scenario(seed=seed, faults=faults), JITTER_S, SPEED)
    result = simulate(config)
    events, truth = from_simulation(result)
    specs = sensor_specs_from_config(result.config.sensors)
    tracker = FixedLagTracker(specs, Q, LAG_MS * 1_000_000, **options).run(
        events, oracle_association(truth)
    )
    scores = [
        score_current_time(tracker.tracks[i], result.truth[i], Q, grid) for i in tracker.tracks
    ]
    return (
        tracker.inner,
        float(np.mean([s.pos_rmse for s in scores])),
        float(np.mean([s.mean_nees for s in scores])),
    )


def in_window(t_ns: int, start: float = WINDOW[0]) -> bool:
    return start <= t_ns / 1e9 < WINDOW[1]


def isolation_stats(inner, faulty):
    """Flag rates from the C5 log: detection on the faulty sensor, false flags elsewhere."""
    hit, false, delays, deltas = [], [], [], []
    first = None
    for t_ns, sid, delta, _std, flagged in inner.clock_log:
        if sid == faulty:
            if in_window(t_ns, WINDOW[0] + SETTLE_S):
                hit.append(flagged)
                deltas.append(delta)
            if flagged and first is None and in_window(t_ns):
                first = t_ns / 1e9 - WINDOW[0]
        else:
            false.append(flagged)
    if faulty is not None:
        delays.append(first if first is not None else float("nan"))
    return hit, false, delays, deltas


def b2_in_window(inner, sensor):
    k = [m for t, s, m in inner.noise_scale_log if s == sensor and in_window(t)]
    return float(np.mean(k)) if k else 1.0


rows = {}
for scenario, (faults, faulty) in SCENARIOS.items():
    for name, options in TRACKERS.items():
        runs = []
        for seed in SEEDS:
            inner, rmse, nees = run_one(faults, seed, options)
            iso = isolation_stats(inner, faulty) if options.get("isolate_timing") else None
            b2 = b2_in_window(inner, faulty) if faulty else None
            runs.append((rmse, nees, iso, b2))
        rows[scenario, name] = runs
        print(f"done: {scenario:28s} {name}")

base, c5 = TRACKERS
lines = [
    "# T10 clock-fault isolation (H5 / C5)",
    "",
    f"Generated by `examples/isolate_faults.py`. {len(SEEDS)} paired seeds {SEEDS}; targets",
    f"x{SPEED} speed; {JITTER_S * 1000:.0f} ms timestamp jitter on every sensor;",
    f"B3 lag {LAG_MS} ms; faults active from {WINDOW[0]:.0f} s to {WINDOW[1]:.0f} s.",
    "Oracle association, synthetic data.",
    "",
    "## Tracking error",
    "",
    f"| Scenario | {base} | {c5} | Change | Seeds better |",
    "|---|---|---|---|---|",
]
for scenario in SCENARIOS:
    a, b = rows[scenario, base], rows[scenario, c5]
    ra, rb = [r[0] for r in a], [r[0] for r in b]
    na, nb = np.mean([r[1] for r in a]), np.mean([r[1] for r in b])
    change = 100 * (np.mean(rb) / np.mean(ra) - 1)
    wins = sum(y < x for x, y in zip(ra, rb, strict=True))
    lines.append(
        f"| {scenario} | {np.mean(ra):.3f} m (NEES {na:.1f}) | {np.mean(rb):.3f} m "
        f"(NEES {nb:.1f}) | {change:+.0f} % | {wins}/{len(SEEDS)} |"
    )

lines += [
    "",
    "## Isolation",
    "",
    f"Detected: share of the faulty sensor's updates flagged, from {SETTLE_S:.0f} s after the",
    "fault starts to its end. False flags: share of updates of the correct sensors that were",
    "flagged, over the whole run. Delay: median time from fault start to the first flag.",
    "Offset: mean estimated offset of the faulty sensor while scored.",
    "B2 multiplier: how noisy B2 believes the faulty sensor is (1 = datasheet).",
    "",
    "| Scenario | Detected | False flags | Delay | Offset | B2 multiplier: B2 / B2+C5 |",
    "|---|---|---|---|---|---|",
]
for scenario, (_faults, faulty) in SCENARIOS.items():
    isos = [r[2] for r in rows[scenario, c5]]
    false = np.mean([f for iso in isos for f in iso[1]]) if isos else 0.0
    if faulty is None:
        lines.append(f"| {scenario} | n/a | {100 * false:.1f} % | n/a | n/a | n/a |")
        continue
    hit = np.mean([h for iso in isos for h in iso[0]])
    delay = np.nanmedian([d for iso in isos for d in iso[2]])
    offset = np.mean([d for iso in isos for d in iso[3]]) * 1000
    k_b2 = np.mean([r[3] for r in rows[scenario, base]])
    k_c5 = np.mean([r[3] for r in rows[scenario, c5]])
    lines.append(
        f"| {scenario} | {100 * hit:.0f} % | {100 * false:.1f} % | {delay:.1f} s | "
        f"{offset:+.0f} ms | {k_b2:.1f} / {k_c5:.1f} |"
    )

out_dir = Path("docs") / "results"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "t10-isolation.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

manifest = {
    "script": "examples/isolate_faults.py",
    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "git_commit": commit,
    "git_dirty": dirty,
    "sentinel_x": sentinel_x.__version__,
    "python": sys.version.split()[0],
    "numpy": np.__version__,
    "platform": platform.system(),
    "seeds": list(SEEDS),
    "settings": {
        "q": Q,
        "lag_ms": LAG_MS,
        "jitter_s": JITTER_S,
        "speed_factor": SPEED,
        "fault_window_s": WINDOW,
        "settle_s": SETTLE_S,
    },
    "scenarios": {k: [repr(f) for f in v[0]] for k, v in SCENARIOS.items()},
    "trackers": TRACKERS,
}
(out_dir / "t10-isolation-manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
)
print()
print("\n".join(lines))
print(f"\nwrote {out_dir.as_posix()}/t10-isolation.md and t10-isolation-manifest.json")
