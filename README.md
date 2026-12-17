# SENTINEL-X

[![CI](https://github.com/Ferdous0092/sentinel-x/actions/workflows/ci.yml/badge.svg)](https://github.com/Ferdous0092/sentinel-x/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Ferdous0092/sentinel-x)](https://github.com/Ferdous0092/sentinel-x/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Real-time camera-LiDAR-radar fusion and multi-object tracking for autonomous driving.**

SENTINEL-X detects and tracks cars from a roadside sensor pole in the CARLA
simulator: lidar clustering, a YOLOX camera detector on four cameras and a
Doppler radar feed an EKF-based multi-target tracker. It runs at 10 Hz on a
laptop GPU, has a C++17 tracker with exact parity to Python, and ships as
ROS 2 nodes in a Docker image. Every number below comes from a script in
`examples/` and is reported with its limits; the CARLA results need CARLA
0.9.16 to record the runs again.

![SENTINEL-X demo](docs/figures/v02_demo.png)

*One frame of the demo video (`examples/demo_video.py`; full video on the
[v0.2.0 release](https://github.com/Ferdous0092/sentinel-x/releases/tag/v0.2.0)):
bird's-eye view (grey lidar, green true cars, red radar detections, coloured
tracks with ID, class and velocity) and the four cameras with YOLOX boxes and
the projected tracks.*

## Key results

| What | Result | Details |
|---|---|---|
| Multi-object tracking on CARLA sensor data | mean MOTA **53-61 %**, mean IDF1 64-67 % on two held-out test sets | results 6, 9 |
| Radar range-rate update in the tracker | velocity error **−26 %** for cars in radar view (test runs) | result 9 |
| Speed, whole pipeline at 10 Hz | **402 → 77 ms** per frame (p95 < 86 ms), RTX 5060 Laptop, TensorRT fp16; 686 of 687 camera boxes still matched | result 11 |
| C++17 tracker | **identical tracks** to Python (same IDs in 10,389 rows), ~130x faster | result 10 |
| ROS 2 nodes in Docker | **identical tracks** to the offline pipeline, no frame lost, 1.4-2.7 ms per node | result 12 |
| Clock faults vs noisy sensors (synthetic) | 40 ms clock faults flagged on 92-98 % of updates, no false flags with one fault at a time (0.7 % when the camera is also noisy); threshold set on the same seeds | result 5 |

Test runs are recorded with seeds that were never used for tuning. MOTA and
IDF1 are scored against every car within 60 m of the pole, including cars
hidden behind buildings that no sensor can see. Read the
[limitations](#limitations-read-before-quoting-any-number) before quoting a
number: one simulated town, one pole, 30 s runs, not hard real-time.

## Try it

With Docker (Linux or WSL 2), no ROS 2 install needed:

```bash
git clone https://github.com/Ferdous0092/sentinel-x.git && cd sentinel-x
docker build -t sentinel-x .
docker run --rm sentinel-x        # tests of the ROS 2 package
```

Python only:

```bash
python -m pip install -e ".[dev,viz]"
pytest                            # 271 tests, also run in CI on Linux, Windows and in Docker
python examples/plot_tracking.py
```

CARLA recordings, the GPU detector and every result: see [Reproduce](#reproduce).

## Tech stack

Python (NumPy, no ML framework in the core) · C++17 (Eigen, GoogleTest, CMake) ·
ONNX Runtime + TensorRT (YOLOX-S, fp16) · OpenCV · ROS 2 Lyrical · Docker ·
CARLA 0.9.16 · GitHub Actions (lint, tests on Linux and Windows, C++, Docker).

## Why timing matters

Real sensors do not deliver data instantly or in order. A camera pipeline with a
neural-network detector may be 100 ms behind a radar, clocks drift when time sync
fails, and a dirty sensor gets noisier without telling anyone. Part 1 of
SENTINEL-X studies what a tracker should do about that:

- fuse **out-of-sequence measurements** (OOSM) with a fixed-lag reorder buffer
  instead of dropping them,
- treat **timestamp uncertainty** as part of the measurement covariance (C1),
- adapt the measurement noise online when a sensor degrades (B2),
- tell a **timing fault** (wrong clock) apart from **sensor degradation**
  (more noise), and correct the clock (C5).

The short names (B1, B3, B2, C1, C5) are defined in [How it works](#trackers).

**Status: v1.0.1.** Part 1 (v0.1): a tested Python core (EKF, OOSM buffer, C1,
adaptive noise, clock-fault isolation, evaluation) and a synthetic benchmark
with paired seeds and run manifests. Part 2 (v0.2): a full perception chain on
**simulated CARLA 0.9.16 sensor data** from a roadside pole: lidar clustering,
a YOLOX camera detector on four cameras, a Doppler radar detector,
camera-lidar fusion and a multi-target tracker that finds its own
associations. Part 3 (v0.3): the tracker in C++17 with exact parity, the
pipeline at 10 Hz on a laptop GPU (TensorRT fp16), and the lidar pipeline as
ROS 2 nodes in Docker. The full story in one document:
[docs/technical-report.md](docs/technical-report.md).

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

The result is a U-curve: too short a lag throws away late camera and lidar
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

One failure matters for later work: under the **clock** fault, the adaptive
filter B2 decides the lidar has become **noisier** (noise multiplier 3.7
against 2.0 when clean). It cannot tell a wrong clock from a noisy sensor.
That confusion is what H5 is about (result 5).

### 4. CARLA traffic (T08)

![CARLA tracking](docs/figures/carla_tracking.png)

CARLA 0.9.16, Town10HD_Opt, 30 autopilot vehicles, 30 s, synchronous mode at
50 Hz, the 5 nearest moving vehicles tracked, process noise q = 1.0, seeds 1 to 3.

| Tracker | RMSE | NEES |
|---|---|---|
| B1 | 0.297 m | 4.0 |
| B3 | **0.247 m** | 3.6 |
| B3+C1+B2 | 0.249 m | 3.5 |

B3 beats B1 by 17 % on simulated CARLA traffic (turns, braking, stops) that the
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

**On CARLA vehicle motion** (the T08 recording, cars turning and braking, 3
sensor seeds, `examples/carla_isolation.py`): **0 % false flags** on all three
sensors without a fault, so manoeuvres are not mistaken for clock errors. With
a +40 ms lidar fault, it is flagged on 44 % of updates and the error improves
by only 1 % (0.264 m to 0.261 m). The traffic is slow (mean 3.5 m/s), so 40 ms
moves a car about 14 cm, which is close to the sensor noise: little to detect,
and little harm done.

## Part 2: CARLA sensor data (v0.2)

Setup for all results below: CARLA 0.9.16, Town10HD_Opt, 30 autopilot cars,
30 s per run, a static pole 4 m high with a 32-channel 360° lidar, four
cameras (960×540, 90°) and a 60°×10° radar. Every setting was chosen on
**dev runs** (seeds 1, 4, 5) by a rule written down before running, then
scored **once** on fresh test seeds that are never used again. Truth comes
from CARLA and is used only for scoring.

### 6. Lidar detection and multi-target tracking (T12, T13)

Lidar points minus an empty-street background, grid clustering, car-size
boxes, then a tracker with Mahalanobis gating, Hungarian assignment and
track confirmation/coasting. No oracle: the tracker decides which detection
belongs to which car. Truth is every car within 60 m, also cars hidden
behind buildings, so MOTA here cannot reach 100 % with one pole.

| Test seeds | MOTA | IDF1 | Note |
|---|---|---|---|
| 10, 11, 12 | 54.4 / 59.3 / 69.0 % (mean 60.9) | 61.9 / 65.5 / 73.0 % | final tracker (T13c) |
| 7 to 12, paired | +4.0 points (6/6 runs) | +9.4 points (6/6) | T13c vs the earlier T13b tracker on the same detections |

Background removal raised detector precision from 24 % to 97 % (dev). The
biggest single fix was a bug: the road is 0.6 m below the rig origin, so the
first height limits threw away most car points
([docs/results/t13b-detector-tuning.md](docs/results/t13b-detector-tuning.md)).
Tuning and identity metrics:
[t13c](docs/results/t13c-tracker-tuning.md), [t13d](docs/results/t13d-idf1.md).

### 7. Camera detector: YOLOX-S on four cameras (T14b)

YOLOX-S (Apache-2.0) as ONNX in ONNX Runtime on the CPU, with letterbox,
decoding and NMS written in NumPy. Scored against the true 3-D boxes
projected into each image, with an occlusion rule frozen before the test.

| | Recall (IoU 0.5) | False boxes per image | Time per image (CPU) |
|---|---|---|---|
| dev seeds 1, 4, 5 | 84.5 % | 0.23 to 0.64 | about 70 to 76 ms |
| test seeds 13, 14, 15 | **86.1 %** (78.4 to 91.0) | 0.17 to 0.58 | about 70 to 110 ms |

[docs/results/t14b-camera-detector.md](docs/results/t14b-camera-detector.md)

### 8. Camera-lidar fusion (T14c)

Lidar boxes are projected into the cameras and matched to YOLOX boxes
(Hungarian on IoU). Matched detections get the camera's class (car, bus,
truck, motorcycle): **62 to 73 % of tracks get a class, tracking unchanged**
(mean dev MOTA 68.1 % with and without). Two ideas were tested and **rejected**
on dev: adding camera-only detections placed by flat-ground ranging (cars cut
off at the image border get a wrong range and become ghosts) and dropping
lidar detections no camera confirms (it also dropped real cars the camera
missed). [docs/results/t14c-camera-lidar-fusion.md](docs/results/t14c-camera-lidar-fusion.md)

### 9. Doppler radar (T15)

The pole does not move, so the road and buildings have **zero** radial
velocity: a Doppler filter removes all 282 clutter returns per frame on the
empty street. The radar measures speed well (range-rate error 0.34 m/s) but
position badly (1 to 1.5 m) and finds only about one moving car in five, so
it does not start tracks; it adds a **range-rate EKF update**
h = (d·v)/|d| to existing tracks.

| Test seeds 16, 17, 18 | Lidar only | + radar (10 Hz) |
|---|---|---|
| Velocity error, cars in radar view | 1.96 m/s | **1.45 m/s** (−26 %, 3/3 runs) |
| Velocity error, all cars | 1.48 m/s | 1.42 m/s (3/3 runs) |
| MOTA / IDF1 | 53.2 / 64.1 % | 53.4 / 64.6 % |

Dev showed only −8 % for cars in view; with 3 + 3 runs it is open whether
that gap is the seeds or chance.
[t15a](docs/results/t15a-radar-detector.md), [t15b](docs/results/t15b-radar-tracking.md)

## Part 3: C++ and speed (v0.3)

### 10. C++ tracker gives the same tracks as Python (v0.3a)

The multi-target tracker, Hungarian algorithm and EKF were ported to C++17
(Eigen, GoogleTest, own CI job). On the same detections, dev runs 1, 4, 5
give **identical tracks** (same IDs in all 10,389 rows, differences below
1.5e-14 m, same MOTA/IDF1) and the C++ tracker is about **130x faster**
(12-17 us vs 1.6-2.3 ms per frame).
[docs/results/v03a-cpp-parity.md](docs/results/v03a-cpp-parity.md)

### 11. The whole pipeline at 10 Hz on a laptop GPU (v0.3b)

Measured stage by stage first: 76 % of the 402 ms per frame was YOLOX
pre-processing and the network, not the tracker. YOLOX moved to the GPU
(ONNX Runtime CUDA, then a TensorRT fp16 engine), resizing to OpenCV, and
post-processing skips hopeless candidates before decoding.

| Dev runs 1, 4, 5 (RTX 5060 Laptop) | CPU baseline (run1) | Final (TensorRT fp16 + OpenCV) |
|---|---|---|
| Per frame, with PNG decoding | 402 ms | **74-78 ms** (p95 81-86 ms) |
| Per frame, processing only | 336 ms | **27-33 ms** (p95 33-40 ms) |
| YOLOX, 4 cameras | 324 ms | 20-22 ms |

The faster detector finds the same cars (686 of 687 boxes paired, IoU
0.998). This is fast enough on average for 10 Hz input on one laptop, **not
hard real-time** (Windows + Python, no deadline guarantee, replay instead of
live sensors). [docs/results/v03b-speed.md](docs/results/v03b-speed.md)

### 12. The lidar pipeline as ROS 2 nodes in Docker (v0.3c)

Three ROS 2 nodes (Lyrical Luth) in one Docker image: `replay` publishes the
recorded lidar at 10 Hz, `lidar_detector` publishes car positions, `tracker`
publishes tracks for RViz. On dev runs 1, 4, 5 the ROS 2 pipeline gives the
**same tracks as the offline tracker** (same IDs in every row, same MOTA and
IDF1, no frame lost); the detector and tracker nodes need 1.4-2.7 ms per
frame. Lidar only so far; the camera detector is not a ROS node yet.
[docs/results/v03c-ros2-docker.md](docs/results/v03c-ros2-docker.md)

## Limitations (read before quoting any number)

### Part 2 (v0.2, CARLA sensors)

- **One simulated town, one pole, 30 s runs**, 3 dev and 3 test runs per
  step. Numbers differ a lot between seeds (lidar-only test MOTA 53 to 61 %
  on different test sets); read them as direction, not as a benchmark.
- **Simulation is kinder than reality.** No rain, glare, sensor noise
  models beyond CARLA's, no calibration error, perfect time sync.
- **Static sensors only.** A moving car would need ego-motion compensation,
  also for the radar (the static world no longer has zero Doppler).
- **Identity switches are still high** (about 40 to 80 per 30 s run) and the
  far range (30 to 60 m) is where all detectors are weakest.
- **Results 1 to 5 still use the synthetic sensors** below; the timing work
  (C1, B2, C5) has not been re-run on the CARLA sensor pipeline yet.
- **Offline replay.** Results 6 to 9 come from recorded runs; the speed
  result 11 is replay on one laptop GPU, not hard real-time; the ROS 2
  nodes (result 12) cover the lidar pipeline only.

### Part 1 (v0.1, synthetic sensors)

- **Preliminary.** Results 1 to 5 stay preliminary until the open audit
  items A2 to A7 and A10 are closed ([docs/audit-plan.md](docs/audit-plan.md)).
- **Sensors are synthetic, also in the CARLA run.** CARLA provides how the
  vehicles move; detections are truth plus modelled noise, latency and jitter.
  No images, point clouds or detectors, no occlusion, no field of view, no
  clutter or false alarms.
- **Oracle data association** in results 1 to 5. The tracker is told which
  target each detection belongs to (Part 2 drops this).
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
- **Python, offline.** Results 1 to 5 run offline in Python; speed, C++ and
  ROS 2 came later (Part 3).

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

Results 4 and 6 to 9 need CARLA 0.9.16 and its own Python environment (the
core never imports CARLA):

```bash
# CARLA venv, simulator running:
python scripts/carla_record.py --out data/carla/town10_seed1.csv --seed 1
# project venv:
python examples/carla_tracking.py data/carla/town10_seed1.csv
```

Part 2 (four cameras, lidar, radar). The camera detector needs the YOLOX-S
ONNX model (Apache-2.0) from the official YOLOX release; how it works:
[docs/explainers/t14b-yolox-camera-detector.md](docs/explainers/t14b-yolox-camera-detector.md).

```bash
# once: the YOLOX-S model into models/ (Git ignores it)
mkdir -p models
curl -L -o models/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
# Windows PowerShell: Invoke-WebRequest <same URL> -OutFile models\yolox_s.onnx

# CARLA venv, simulator running: empty street once, then one run per seed
python scripts/carla_record_sensors.py --out data/carla/c4/background --vehicles 0
python scripts/carla_record_sensors.py --out data/carla/c4/run1 --seed 1
# project venv:
python -m pip install -e ".[dev,viz,camera,video]"
python examples/carla_mot.py data/carla/c4/run1 data/carla/c4/background   # result 6
python examples/camera_detections.py data/carla/c4/run1 data/carla/c4/background   # 7
python examples/fuse_detections.py data/carla/c4/background data/carla/c4/run1     # 8
python examples/radar_tracking.py data/carla/c4/background data/carla/c4/run1      # 9
python examples/demo_video.py data/carla/c4/background data/carla/c4/run1         # video
```

ROS 2 + Docker (result 12; Ubuntu or WSL 2 with Docker, no ROS install needed):

```bash
docker build -t sentinel-x .
docker run --rm sentinel-x        # tests of the ROS package
docker run --rm -v "$PWD/data:/data:ro" -v "$PWD/results:/results" sentinel-x \
    ros2 launch sentinel_x_ros pipeline.launch.py run:=/data/carla/c4/run1 \
    background:=/data/carla/c4/background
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
  carla_sensors.py     CARLA sensor recordings, frames, pinhole camera model
  lidar_detection.py   background removal, clustering, car boxes
  camera_detection.py  YOLOX in ONNX Runtime: letterbox, decoding, NMS
  radar_detection.py   Doppler filter and clustering
  fusion.py            camera-lidar matching, class labels
  association.py       Hungarian algorithm
  mot.py               multi-target tracker, CLEAR MOT and IDF1
  radar_tracking.py    radar range-rate EKF update
  parity.py            shared track-file format for the C++ and ROS 2 parity checks
  seeds.py             dev seeds and already-used test seeds
  oracle.py            oracle association for the synthetic study (results 1 to 5)
ros2/sentinel_x_ros/   ROS 2 nodes (replay, lidar detector, tracker), launch file
cpp/                   C++17 core: EKF, Hungarian, tracker, GoogleTest
Dockerfile             ROS 2 Lyrical image with SENTINEL-X (CI job docker)
examples/              the scripts behind every result above
scripts/               CARLA recorder, preflight, repository hygiene
tests/                 pytest suite
docs/results/          committed result tables with run manifests
docs/figures/          the figures in this README
docs/decisions/        decision log (ADRs)
docs/explainers/       plain-language notes on the v0.2 and v0.3 methods
docs/requirements.md   requirements and task list with acceptance criteria
environment/           machine preflight and pinned versions
```

## Roadmap

- [x] T00 to T08: foundation, preflight, schema, EKF, OOSM buffer, C1, B2,
      pilot, first CARLA replay ([CHANGELOG](CHANGELOG.md))
- [x] T09 v0.1 release
- [x] T10 H5: isolate clock faults from noise degradation (C5, v0.1.1)
- [x] v0.2: detections from CARLA sensors (lidar clustering, YOLOX on four
      cameras, Doppler radar), camera-lidar fusion, real data association,
      radar range rate in the tracker, demo video
- [x] v0.3a: C++ tracker with parity tests
- [x] v0.3b: real-time pipeline at 10 Hz (GPU, TensorRT fp16)
- [x] v0.3c: ROS 2 nodes (lidar pipeline) in Docker
- [x] v1.0: key results, Docker quickstart, technical report
- [ ] Camera detector (YOLOX on the GPU) and radar as ROS 2 nodes (NVIDIA container toolkit)
- [ ] C++ tracker as a ROS 2 node; RViz demo
- [ ] Edge deployment on a Jetson Orin Nano Super (TensorRT on the board, FPS and latency)
- [ ] Fewer identity switches; a moving ego vehicle (ego-motion compensation)
- [ ] Timing faults (C1, B2, C5) on the CARLA sensor pipeline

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
