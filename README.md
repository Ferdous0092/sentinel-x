# SENTINEL-X

[![CI](https://github.com/Ferdous0092/sentinel-x/actions/workflows/ci.yml/badge.svg)](https://github.com/Ferdous0092/sentinel-x/actions/workflows/ci.yml)

**Timing-aware multi-sensor tracking for automated driving.**

Real sensors do not deliver data instantly or in order. A camera pipeline with a
neural-network detector may be 100 ms behind a radar, clocks drift when time sync
fails, and a dirty sensor gets noisier without telling anyone. SENTINEL-X studies
what a tracker should do about that:

- fuse **out-of-sequence measurements** (OOSM) correctly instead of dropping them,
- treat **timestamp uncertainty** as part of the measurement covariance (C1),
- tell a **timing fault** (wrong clock) apart from **sensor degradation** (more
  noise), using the fact that a clock error causes an error proportional to the
  target's velocity and noise does not (hypothesis H5 under C5, see
  [ADR-0005](docs/decisions/0005-contribution-registry.md)).

> Status: early development (v0.1, pure Python core). The simulator exists and is
> tested. The filters, the comparison and the plots are not written yet, so this
> README makes no performance claims.

## Quickstart

Python 3.12 is the project's reference version
([ADR-0006](docs/decisions/0006-python-and-os-environment.md)); 3.10 to 3.13 work
for the core.

```bash
git clone https://github.com/Ferdous0092/sentinel-x.git
cd sentinel-x
python3.12 -m venv .venv          # Windows: py -V:3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

python scripts/preflight.py       # check this machine against the requirements
pytest                            # run the tests
python examples/inspect_scenario.py
```

## The simulator (`sentinel_x.sim`)

It answers one question: *what does the fusion node receive?* Every measurement
carries three times, and keeping them apart is the point of the project:

| Field       | Meaning                                                     | Tracker may use it? |
|-------------|-------------------------------------------------------------|---------------------|
| `true_time` | when the sensor actually captured the data                  | no (ground truth)   |
| `t_stamp`   | when the sensor *says* it captured it (clock error, jitter) | yes                 |
| `t_arrival` | when the fusion node receives it (`true_time + latency`)    | yes                 |

What it models:

- **Targets**: 2D constant velocity with white-noise acceleration, simulated on a
  1 ms physics grid with the exact discretisation of the model.
- **Sensors**: `position` (LiDAR or camera detections) and `range_bearing`
  (radar, non-linear, hence the EKF). Each has a rate, a phase, noise,
  `latency_min + Exponential(latency_jitter)` delay, timestamp jitter and drops.
- **Faults**: `ClockOffsetFault` (step offset and/or drift) and
  `NoiseDegradationFault` (noise multiplied in a time window). The tracker is
  told about neither.
- **Reproducibility**: one master seed; each target and each sensor/target pair
  gets its own random stream, so adding a sensor does not change anything else.

```python
from sentinel_x.sim import ClockOffsetFault, default_scenario, simulate

fault = ClockOffsetFault("lidar", t_start=5.0, t_end=15.0, offset=0.04)
result = simulate(default_scenario(seed=0, faults=(fault,)))

for m in result.measurements:  # sorted by arrival, like a real fusion node
    ...  # m.z, m.t_stamp, m.t_arrival, m.sensor_id
```

### Deliberate simplifications in v0.1

- The filter's motion model will match the truth exactly (no manoeuvres), so
  errors come from timing and sensors, not model mismatch. This is the
  favourable case.
- Known data association: each measurement carries its `target_id`.
- No clutter, no ego-motion, fixed sensor positions, isotropic camera noise.

These get lifted in v0.2 (CARLA) where they matter.

## Layout

```
src/sentinel_x/
  motion_models.py        constant-velocity F(dt) and Q(dt)
  measurement_models.py   h(x) for position and range/bearing
  sim/
    trajectory.py         ground-truth motion
    sensors.py            SensorConfig, Measurement, measurement generation
    faults.py             clock offset and noise degradation
    scenario.py           ScenarioConfig, simulate(), OOSM detection, default scenario
tests/                    pytest suite (run in CI on Linux and Windows)
examples/                 runnable scripts
scripts/                  stand-alone tools (repository hygiene, machine preflight)
docs/requirements.md      requirements, tiers and task list with acceptance criteria
docs/decisions/           decision log (ADRs)
environment/              environment manifest, preflight records, pinned versions
```

## Roadmap

The project is built in small tasks, each with written acceptance criteria
([docs/requirements.md](docs/requirements.md)). The research core (tier A) never
depends on a GPU, a simulator or ROS 2.

- [x] Simulator with clock and noise faults (part of T03)
- [x] T00 Repository foundation: decision log, requirements, hygiene check
- [x] T01 Machine preflight and Python environment
- [x] T02 Measurement schema with isolated ground truth
- [x] T04 Constant-velocity KF/EKF and baseline B1
- [x] T05 Event replay and fixed-lag OOSM (B3)
- [x] T06 C1: timestamp-uncertainty covariance
- [x] T07 Quality corruption, adaptive baseline, pilot results ([docs/results/t07-pilot.md](docs/results/t07-pilot.md))
- [x] T08 First CARLA 0.9.16 recording replayed through the core (`scripts/carla_record.py`, `sentinel_x.carla_replay`)
- [ ] T09 v0.1 release: plots, limitations, short clip

Later: camera (YOLO, TensorRT), LiDAR clustering, radar DSP lab, C++ port,
ROS 2 Jazzy, timing-fault isolation (H5).

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, Wiley, 2001 (CV model, Sec. 6.2.2).
- Y. Bar-Shalom, "Update with out-of-sequence measurements in tracking: exact
  solution", *IEEE Trans. Aerospace and Electronic Systems*, 38(3), 2002.
