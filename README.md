# SENTINEL-X

[![CI](https://github.com/Ferdous0092/sentinel-x/actions/workflows/ci.yml/badge.svg)](https://github.com/Ferdous0092/sentinel-x/actions/workflows/ci.yml)

**Timing-aware multi-sensor tracking for automated driving.**

Real sensors do not deliver data instantly or in order. A camera pipeline with a
neural-network detector may be 100 ms behind a radar, clocks drift when time sync
fails, and a dirty sensor gets noisier without telling anyone. SENTINEL-X studies
what a tracker should do about that:

- fuse **out-of-sequence measurements** (OOSM) with a fixed-lag reorder buffer
  instead of dropping them,
- treat **timestamp uncertainty** as part of the measurement covariance (C1),
- adapt the measurement noise online when a sensor degrades (B2),
- tell a **timing fault** (wrong clock) apart from **sensor degradation**
  (more noise), and correct the clock (C5, hypothesis H5, see
  [ADR-0005](docs/decisions/0005-contribution-registry.md)).

**Status: v0.1.1.** A tested Python core (EKF, OOSM buffer, C1, adaptive noise,
clock-fault isolation, evaluation), a synthetic benchmark with paired seeds and a run manifest, and a
first replay of real CARLA 0.9.16 traffic. Every number below comes from a script
in `examples/` that anyone can re-run.

## Results

All scores are **current-time** position errors: every 10 ms the tracker is asked
"where is each target *now*?" and answers by predicting its newest available
belief forward. This punishes a tracker that waits too long for late data, not
only one that is inaccurate. NEES is the filter's own consistency check: for a
4-state filter the ideal value is 4; far above 4 means the filter is
over-confident.

### 1. Dropping late measurements wastes most of the data (T05)

![Lag trade-off](docs/figures/lag_tradeoff.png)

Default scenario, seeds 1 to 3. **B1** processes messages in arrival order and
drops anything older than its current state; **B3** holds messages in a fixed-lag
buffer and processes them in timestamp order.

| Tracker | Data used | Current-time RMSE |
|---|---|---|
| B1 (drop OOSM) | 34 % | 0.268 m |
| B3, 75 ms lag | 77 % | **0.153 m** (−43 %) |
| B3, 300 ms lag | 100 % | 0.244 m |

The U-curve is the point: too short a lag throws away late camera and lidar
data, too long a lag makes every answer stale.

### 2. Timestamp jitter: inflate R the right way (T06)

![Jitter comparison](docs/figures/jitter.png)

Targets 3× faster than default, 50 ms timestamp jitter on every sensor, B3 lag
150 ms, seeds 1 to 3.

| Tracker | RMSE | NEES |
|---|---|---|
| B3 | 0.364 m | 19 |
| B3 + constant inflation, R × κ (best of κ = 2, 4) | 0.331 m | 7.3 |
| B3 + C1 (R += σₜ² J Jᵀ, J = H·velocity) | **0.271 m** | 4.5 |

C1 is 26 % better than B3 and 18 % better than the best hand-tuned constant,
and it keeps NEES between 4.3 and 4.5 at every jitter level from 0 to 50 ms. A
constant κ cannot do that: it is too cautious at low jitter and too
confident at high jitter. With zero jitter C1 and B3 give identical results (tested).

### 3. Pilot under faults (T07)

5 paired seeds, targets 2× faster, 20 ms jitter, faults active from 5 s to 15 s.
Full table and run manifest: [docs/results/t07-pilot.md](docs/results/t07-pilot.md).

| Scenario | B3 | B3+C1+B2 | Change | Seeds better |
|---|---|---|---|---|
| clean | 0.197 m | 0.188 m | −5 % | 5/5 |
| camera noise ×4 | 0.247 m | 0.196 m | −21 % | 5/5 |
| lidar clock +40 ms | 0.260 m | 0.213 m | −18 % | 5/5 |
| both | 0.303 m | 0.240 m | −21 % | 5/5 |

The interesting failure: under the **clock** fault, the adaptive filter B2 decides
the lidar has become **noisier** (noise multiplier 3.7 against 2.0 when clean). It
cannot tell a wrong clock from a noisy sensor. That confusion is what H5 is about
(result 5).

### 4. Real CARLA traffic (T08)

![CARLA tracking](docs/figures/carla_tracking.png)

CARLA 0.9.16, Town10HD_Opt, 30 autopilot vehicles, 30 s, synchronous mode at
50 Hz, the 5 nearest moving vehicles tracked, process noise q = 1.0, seeds 1 to 3.

| Tracker | RMSE | NEES |
|---|---|---|
| B1 | 0.297 m | 4.0 |
| B3 | **0.247 m** | 3.6 |
| B3+C1+B2 | 0.249 m | 3.5 |

B3 beats B1 by 17 % on real driving (turns, braking, stops) that the
constant-velocity model does not match. C1 and B2 change nothing here, as
expected: this run has small default jitter and no faults, so there is nothing
for them to fix. Their evidence is the pilot above, not this run.

### 5. Telling a wrong clock from a noisy sensor (T10)

A clock that is off by δ makes the sensor report where the target was δ
seconds earlier, so its innovations point **along the target's velocity** and
grow with speed: y ≈ −J δ with J = H·velocity. Extra noise has no such
pattern. C5 estimates δ per sensor by weighted least squares with forgetting
(about 1 s of memory), compares it with the **median** of all sensors (the
fused state is pulled a little towards a faulty sensor, which makes the
correct ones look slightly early), flags a sensor when the offset is above
5 ms and 4 standard errors, and then shifts its measurements back by δ.

Same setup as the pilot, 5 paired seeds. Full tables:
[docs/results/t10-isolation.md](docs/results/t10-isolation.md).

| Scenario | Detected | False flags | Delay | Estimated offset | RMSE vs B3+C1+B2 |
|---|---|---|---|---|---|
| clean | n/a | 0.0 % | n/a | n/a | ±0 % |
| camera noise ×4 | n/a | 0.0 % | n/a | n/a | ±0 % |
| lidar clock +40 ms | 96 % | 0.0 % | 1.2 s | +34 ms | −8 % (5/5 seeds) |
| lidar clock −40 ms | 97 % | 0.0 % | 1.1 s | −35 ms | −6 % (5/5) |
| radar clock +40 ms | 98 % | 0.0 % | 1.1 s | +37 ms | −11 % (5/5) |
| camera clock +40 ms | 92 % | 0.0 % | 0.7 s | +37 ms | −8 % (5/5) |
| lidar drift 0 → 50 ms | 35 % | 0.0 % | 6.9 s | +19 ms | −3 % (5/5) |
| camera noise + lidar clock | 48 % | 0.7 % | 1.7 s | +30 ms | −6 % (5/5) |

"Detected" is the share of the faulty sensor's updates flagged from 1 s after
the fault starts. Noise faults are never mistaken for clock faults, and NEES
moves back towards 4 in every clock scenario. Two weak spots: a slow **drift**
is only flagged once it has grown to about 35 ms, and when the camera is noisy
**at the same time**, the median reference gets vaguer and the lidar fault is
flagged only half the time. A version that weighted the median by precision
was tried and rejected: the lidar is the most precise sensor, so it became the
reference and the two correct sensors were blamed instead.

**On real CARLA motion** (the T08 recording, cars turning and braking, 3 sensor
seeds, `examples/carla_isolation.py`): **0 % false flags** on all three sensors
without a fault, so manoeuvres are not mistaken for clock errors. With a +40 ms
lidar fault, it is flagged on 44 % of updates and the error improves by only
1 % (0.264 m to 0.261 m). The traffic is slow (mean 3.5 m/s), so 40 ms moves a
car about 14 cm, which is close to the sensor noise: little to detect, and
little harm done.

## Limitations (read before quoting any number)

- **Sensors are synthetic, also in the CARLA run.** CARLA provides how the
  vehicles move; detections are truth plus modelled noise, latency and jitter.
  No images, point clouds or detectors, no occlusion, no field of view, no
  clutter or false alarms.
- **Oracle data association.** The tracker is told which target each detection
  belongs to. Real association errors would change every number.
- **2D constant-velocity model.** In the synthetic runs it matches the truth
  exactly (the favourable case). The CARLA run is the only test with model
  mismatch.
- **Static sensor rig.** No ego-motion; C1's Jacobian would need an ego-rotation
  term on a moving car.
- **C1 is told the true jitter size.** Behaviour when the declared timestamp
  uncertainty is wrong is not tested yet.
- **Small pilot.** 5 seeds, 3 targets, one family of scenarios, no confidence
  intervals. The pilot shows direction, not statistical significance.
- **C5 assumes a majority of correct clocks** (needs at least three sensors)
  and one constant offset per sensor. Its threshold (5 ms, 4 standard errors)
  was set on these same synthetic scenarios. The only real-motion check is
  one 30 s CARLA recording (no false flags), which is far too little to
  state a false-alarm rate.
- **Not new methods.** Fixed-lag OOSM handling (Bar-Shalom 2002), timestamp
  uncertainty in the covariance (Veibäck et al. 2018) and innovation-based noise
  adaptation (Mehra 1970) are established. This project is an engineering study
  that implements, tests and compares them under timing faults.
- **Python, offline.** Not real-time, no C++ and no ROS 2 yet.

## Reproduce

Python 3.12 is the reference version
([ADR-0006](docs/decisions/0006-python-and-os-environment.md)); 3.10 to 3.13 work
for the core.

```bash
git clone https://github.com/Ferdous0092/sentinel-x.git
cd sentinel-x
python3.12 -m venv .venv          # Windows: py -V:3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,viz]"

pytest                            # full test suite (also runs in CI on Linux and Windows)
python examples/plot_tracking.py  # one scenario, B1 EKF
python examples/compare_lag.py    # result 1
python examples/compare_jitter.py # result 2 (about a minute)
python examples/pilot.py          # result 3, rewrites docs/results/
python examples/isolate_faults.py # result 5, rewrites docs/results/
```

Result 4 needs CARLA 0.9.16 and its own Python environment (the core never
imports CARLA):

```bash
# CARLA venv, simulator running:
python scripts/carla_record.py --out data/carla/town10_seed1.csv --seed 1
# project venv:
python examples/carla_tracking.py data/carla/town10_seed1.csv
```

Recordings go to `data/`, which Git ignores; raw data is never committed
([ADR-0001](docs/decisions/0001-scope-tiers-and-software-only-core.md)).

## How it works

### Three clocks per measurement

| Field | Meaning | Tracker may use it? |
|---|---|---|
| true capture time | when the sensor actually captured the data | no (ground truth) |
| `capture_time_ns` | when the sensor *says* it captured it (clock error, jitter) | yes |
| `arrival_time_ns` | when the fusion node receives it | yes |

Times are integer nanoseconds ([ADR-0004](docs/decisions/0004-time-representation.md)).
Ground truth lives in separate `TruthRecord`s that the trackers never see
([ADR-0003](docs/decisions/0003-truth-isolation.md)).

### Trackers

| Name | What it does |
|---|---|
| B1 | EKF, messages in arrival order, out-of-sequence ones dropped |
| B3 | B1 behind a fixed-lag buffer that reorders by timestamp |
| +κ | constant inflation of R (the obvious hand-tuned fix for jitter) |
| C1 | adds σₜ² J Jᵀ to R, where J is how far the target moves per second of timestamp error |
| B2 | per-sensor noise multiplier, updated from the innovations (Mehra-style), clipped to [1, 100] |
| C5 | per-sensor clock-offset estimate from innovations along J; flags and corrects a sensor whose offset stands out from the median |

### Simulator

2D constant-velocity targets on a 1 ms grid; `position` sensors (lidar, camera)
and a `range_bearing` radar (non-linear, hence the EKF), each with rate, noise,
latency, timestamp jitter and drops. Faults: `ClockOffsetFault` and
`NoiseDegradationFault`, which the trackers are not told about. One master seed
with independent streams per target and sensor, so adding a sensor changes
nothing else.

## Layout

```
src/sentinel_x/
  sim/                 synthetic targets, sensors, faults, scenarios
  events.py            measurement event schema, truth records, JSONL I/O
  ekf.py               EKF predict/update, C1, B2, tracker B1
  fault_isolation.py   clock-offset estimation and isolation (C5)
  fixed_lag.py         fixed-lag reorder buffer B3
  evaluation.py        RMSE, NEES, NIS, current-time scoring
  carla_replay.py      CARLA recording -> simulator result
examples/              the scripts behind every result above
scripts/               CARLA recorder, preflight, repository hygiene
tests/                 pytest suite
docs/results/          committed result tables with run manifests
docs/figures/          the figures in this README
docs/decisions/        decision log (ADRs)
docs/requirements.md   requirements and task list with acceptance criteria
environment/           machine preflight and pinned versions
```

## Roadmap

- [x] T00 to T08: foundation, preflight, schema, EKF, OOSM buffer, C1, B2,
      pilot, first CARLA replay ([CHANGELOG](CHANGELOG.md))
- [x] T09 v0.1 release
- [x] T10 H5: isolate clock faults from noise degradation (C5, v0.1.1)
- [ ] v0.2: detections from CARLA sensors (camera + detector, lidar clustering,
      radar), field of view and occlusion, real data association
- [ ] v0.3: C++ port, ROS 2 Jazzy, Docker

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, Wiley, 2001.
- Y. Bar-Shalom, "Update with out-of-sequence measurements in tracking: exact
  solution", *IEEE Trans. Aerospace and Electronic Systems*, 38(3), 2002.
  doi:10.1109/TAES.2002.1039398
- C. Veibäck, G. Hendeby, F. Gustafsson, "Uncertain timestamps in linear state
  estimation", *IEEE Trans. Aerospace and Electronic Systems*, 2018.
  doi:10.1109/TAES.2018.2869648
- R. K. Mehra, "On the identification of variances and adaptive Kalman
  filtering", *IEEE Trans. Automatic Control*, 15(2), 1970.
  doi:10.1109/TAC.1970.1099422
- A. Dosovitskiy et al., "CARLA: An open urban driving simulator", *CoRL*, 2017.
