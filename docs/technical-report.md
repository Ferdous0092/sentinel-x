# SENTINEL-X: Technical Report

**Real-time camera-LiDAR-radar fusion and multi-object tracking for autonomous driving**

Soaib Ferdous · Version 1.0.1 · December 2026 ·
[github.com/Ferdous0092/sentinel-x](https://github.com/Ferdous0092/sentinel-x)

## Summary

SENTINEL-X is a multi-sensor perception and tracking system, built and
evaluated in the CARLA driving simulator. A roadside pole carries a lidar,
four cameras and a Doppler radar. Each sensor has its own detector (lidar
clustering, the YOLOX-S neural network, a Doppler filter); an extended Kalman
filter (EKF) multi-target tracker associates the detections, fuses them and
estimates position and velocity of every car. Before the perception chain, a
synthetic study looked at timing: late, out-of-order and badly time-stamped
measurements, and how to tell a wrong sensor clock from a noisy sensor.

The system was then engineered for deployment: the tracker was ported to
C++17 with parity checks (same track IDs, positions equal to about
1e-14 m), the whole pipeline was brought from 402 ms to 77 ms per frame (10 Hz
input) on a laptop GPU with TensorRT, and the lidar pipeline runs as ROS 2
nodes in a Docker image that CI builds on every change.

Main results (details in Section 5): mean MOTA 53-61 % on held-out test
runs; radar range rate reduces the velocity error by 26 % for cars in
radar view; 74-78 ms per frame on three runs, with 686 of 687 camera boxes
still matched; C++ and ROS 2 versions give identical tracks to the Python
reference. These are simulation results from one town and one sensor pole
(Section 6).

## 1. Problem and scope

A tracker answers "where is every object now, and how fast is it moving?"
from noisy detections that arrive late, out of order and from sensors with
different strengths: lidar measures position well, a camera recognises what
an object is, a radar measures radial speed directly. The project has three
goals:

1. **Perception and tracking on realistic sensor data**: from raw lidar
   points, images and radar returns to tracks, without being told which
   detection belongs to which car ("oracle association").
2. **Timing**: handle late and out-of-sequence measurements, timestamp
   uncertainty and clock faults correctly.
3. **Engineering**: tested code, measured speed, a C++ core, ROS 2 and
   Docker, so the result is closer to how automotive software is built.

Out of scope: a moving ego vehicle, real-world data, hard real-time
guarantees and new estimation theory (the timing methods are established;
see Section 7).

## 2. System overview

```
              CARLA 0.9.16 (Town10HD_Opt, 30 autopilot cars, 20 Hz)
                                     |
        roadside pole, 4 m: lidar 32 ch 360 deg | 4 cameras 960x540 | radar
                                     |
   lidar_detection        camera_detection (YOLOX-S)     radar_detection
   background removal,    letterbox, ONNX Runtime        Doppler filter,
   grid clustering,       (CPU / CUDA / TensorRT fp16),  clustering
   car-size boxes         decoding, NMS
          \                        |                          /
           \------ fusion: project lidar boxes into cameras,  /
                   Hungarian matching on IoU -> class label  /
                                     |                       /
                  multi-target tracker (EKF, constant velocity)
                  chi-square gating, Hungarian assignment, M-of-N
                  confirmation, coasting, radar range-rate update
                                     |
                       tracks: ID, class, position, velocity
```

Implementation: Python 3.12 with NumPy only in the core (no deep-learning
framework; YOLOX runs through ONNX Runtime), C++17 with Eigen for the
tracker, ROS 2 Lyrical in Docker for deployment. 271 Python tests, 13 C++
tests and 9 ROS package tests run in GitHub Actions on Linux, Windows, in a
C++ job and inside the Docker image.

## 3. Methods

### 3.1 Data

`scripts/carla_record_sensors.py` records synchronous CARLA runs (30 s,
600 ticks at 20 Hz): lidar point clouds, radar returns (depth, azimuth,
altitude, radial velocity), camera images and the true 3-D box of every
vehicle. Each run has a traffic seed. An empty-street run (no vehicles) is
recorded once and used as the static background.

### 3.2 Detectors

- **Lidar** (T12, T13b): subtract the empty-street background on a 0.75 m
  grid, cluster the remaining points (connected components), fit a box by
  PCA and keep car-sized boxes. The road height is estimated from the empty
  street; the first version used height limits 0.6 m too high, which was
  the biggest single bug of the project.
- **Camera** (T14b): YOLOX-S (Ge et al. 2021, COCO-trained, Apache-2.0) as
  ONNX. Pre-processing (letterbox), box decoding and non-maximum suppression
  are written in NumPy so they can be tested without the model.
- **Radar** (T15): the pole is static, so the road and buildings have zero
  radial velocity; a Doppler threshold removes all 282 static returns per
  frame of the empty street, the rest is clustered.

### 3.3 Tracker

Each track is an EKF with a 2-D constant-velocity state [x, y, vx, vy].
Lidar measurement noise is modelled in polar form (larger along the line of
sight, with a small outward bias), rotated into the rig frame. Per frame:
predict all tracks; gate detections by Mahalanobis distance (chi-square,
99 %); assign with the Hungarian algorithm (Jonker-Volgenant variant,
Jonker and Volgenant 1987); a second round matches left-over detections
within 3 m to confirmed tracks that got nothing; update with the Joseph
form; confirm after 3 hits; delete tentative tracks after 2 misses and
confirmed ones after 15. The settings were chosen on dev runs by a
pre-declared rule (highest mean dev MOTA).

**Fusion** (T14c): lidar boxes are projected into the four cameras and
matched to YOLOX boxes; a matched track inherits the camera's class.
**Radar** (T15b): radar detections do not start tracks (low recall, poor
position); they update existing tracks with the range rate
h = (d · v) / |d|, a nonlinear measurement with Jacobian
dh/dp = (v − h d/|d|) / |d|, dh/dv = d / |d|.

### 3.4 Timing (Part 1, synthetic sensors)

A simulator generates measurements with three clocks each: true time, the
sensor's time stamp and arrival time. On top of a baseline EKF (B1, drops
late data) the project compares: a fixed-lag reorder buffer (B3,
Bar-Shalom 2002 for the OOSM problem); timestamp uncertainty added to the
measurement covariance, R + σ² J Jᵀ with J = H·velocity (C1, the idea of
Veibäck et al. 2018); innovation-based noise adaptation (B2, after Mehra
1970); and C5, which estimates a per-sensor clock offset from the
correlation of innovations with velocity and compares it with the median
of all sensors, so a clock fault is not mistaken for extra noise.

### 3.5 Engineering

- **C++17 port** (v0.3a): EKF, Hungarian algorithm and tracker, with tests
  that read tracks written by the Python tracker and require the same
  result.
- **Speed** (v0.3b): stage-by-stage timing first, then YOLOX on the GPU
  (ONNX Runtime CUDA, then a TensorRT fp16 engine), OpenCV resizing and PNG
  reading, and post-processing that skips candidates whose objectness is
  already below the threshold (exactly the same output).
- **ROS 2 + Docker** (v0.3c): nodes `replay` → `/lidar/points` →
  `lidar_detector` → `/detections` → `tracker` → `/tracks`; float64 messages
  and reliable QoS so the result can be compared with the offline pipeline
  number for number.

## 4. Evaluation protocol

- **Metrics**: CLEAR MOT (MOTA, MOTP, identity switches; Bernardin and
  Stiefelhagen 2008) with a 2 m match threshold against every car within 60 m
  of the pole (including cars hidden behind buildings), IDF1 (Ristani et al.
  2016), current-time RMSE and NEES (filter consistency, ideal 4) for the
  timing study, recall and false boxes per image for the camera.
- **Dev/test separation**: all tuning on dev seeds (1, 4, 5). Every test set
  is recorded with fresh seeds and scored once; after that it is "spent"
  and never used for tuning (seeds 2, 3, 7-18 are spent). Several early
  numbers dropped on test (dev MOTA 64.7 % → test 58.4 % for one detector
  version), which is reported.
- **Paired comparisons**: two methods on the same runs, with the number of
  runs in which one is better.
- **Manifests**: result files record the git commit, whether the tree was
  dirty, and versions.

## 5. Results

### 5.1 Perception and tracking on CARLA sensor data

| Result | Dev | Test (held-out seeds) |
|---|---|---|
| Lidar detector precision after background removal | 24 % → 97 % | |
| Camera detector recall (IoU 0.5), 4 cameras | 84.5 % | 86.1 % (seeds 13-15) |
| Tracker MOTA, lidar (T13c) | 79.4 / 68.3 / 56.8 % | 54.4 / 59.3 / 69.0 %, mean 60.9 % (seeds 10-12) |
| Tracker IDF1, lidar (T13c) | 72.4 / 69.4 / 58.1 % | 61.9 / 65.5 / 73.0 % |
| T13c vs earlier tracker, same detections | | +4.0 MOTA points, 6/6 runs (seeds 7-12) |
| Tracks that get a class from the camera | 62-73 % | |
| Radar range rate: velocity error, cars in radar view | −8 % | 1.96 → 1.45 m/s, −26 %, 3/3 runs (seeds 16-18) |
| MOTA / IDF1 with radar (seeds 16-18) | | 53.4 / 64.6 % (53.2 / 64.1 % without) |

The detector is the bottleneck: the tracker adds only 1-2 points of recall
over the detections it gets, and identity switches remain high (40-80 per
30 s run).

### 5.2 Timing study (synthetic sensors)

| Experiment | Result |
|---|---|
| Fixed-lag buffer vs dropping late data | 0.268 → 0.153 m RMSE (−43 %) at 75 ms lag; 300 ms lag is worse again (U-curve) |
| C1 under 50 ms timestamp jitter | 0.364 → 0.271 m (−26 %), NEES 19 → 4.5; best constant inflation 0.331 m |
| C1 + B2 under faults, 5 paired seeds | −5 % (clean) to −21 % (noise and clock faults), 5/5 seeds each |
| C5 clock-fault isolation | 40 ms faults flagged on 92-98 % of updates, no false flags with one fault at a time (0.7 % when the camera is also noisy), RMSE −6 to −11 %; slow drift only 35 %; threshold set on the same seeds |
| CARLA vehicle motion (synthetic detections), no fault | C5: 0 % false flags; B3 0.247 m vs B1 0.297 m RMSE |

### 5.3 Engineering

| Result | Number |
|---|---|
| C++ tracker vs Python, dev runs 1, 4, 5 | identical IDs in 10,389 rows, differences < 1.5e-14 m; 12-17 µs vs 1.6-2.3 ms per frame (~130x) |
| Whole pipeline, run1, CPU baseline | 402 ms per frame (YOLOX pre-processing 46 %, network 30 %) |
| + YOLOX on GPU (CUDA) | 187 ms |
| + OpenCV, faster post-processing | 88 ms |
| + TensorRT fp16 | 77 ms; 74-78 ms on runs 1, 4, 5 (p95 81-86 ms); 27-33 ms without PNG decoding |
| Detections after the speed changes | 686 of 687 boxes paired, IoU 0.998 |
| ROS 2 pipeline vs offline, runs 1, 4, 5 | identical tracks and metrics, 300/300 frames; 1.4-1.5 ms (detector), 2.2-2.7 ms (tracker) per frame |

## 6. Limitations

- **Simulation only, one town, one static pole, 30 s runs**, 3 dev and 3
  test runs per step. Seed-to-seed variation is large (test MOTA 54-69 %
  within one test set); read the numbers as direction, not as a benchmark.
- **Simulation is kinder than reality**: no weather, calibration error or
  time-sync error in the CARLA sensor runs.
- **No ego-motion**: a moving vehicle needs motion compensation, also for
  the radar.
- **Timing study on synthetic sensors** with oracle association and a
  constant-velocity truth; C1 knows the true jitter size; C5 assumes a
  majority of correct clocks, and its thresholds were set on the same
  scenarios.
- **Not hard real-time**: Windows and Python, replay from disk, one laptop;
  p95, not worst case. The ROS 2 nodes cover the lidar pipeline only.

## 7. What is new and what is not

The methods are established: EKF tracking, the Hungarian algorithm, fixed-lag
OOSM handling, timestamp uncertainty in the covariance, adaptive noise. The
contribution is engineering and evaluation: one system that goes from raw
simulated sensors to tracks, implemented and tested end to end, with held-out
test sets, paired comparisons, parity checks between three implementations
(Python, C++, ROS 2) and measured speed, and with negative results kept
(rejected fusion ideas, a rejected precision-weighted reference for C5,
results that fell on test).

## 8. Lessons learned

1. **Measure before optimising.** Porting the tracker to C++ would have saved
   about 8 ms per frame; YOLOX pre-processing took 186 ms.
2. **Check the data before the algorithm.** The worst error was a frame
   convention (road 0.6 m below the rig origin), found by a diagnosis
   script, not by tuning.
3. **Keep the test set untouched.** Dev scores were optimistic for the lidar
   detector (64.7 % dev, 58.4 % test MOTA); the camera and radar results held
   up on test. Fresh seeds per test made both visible.
4. **Parity tests make ports safe.** Comparing C++ and ROS 2 against the
   Python reference row by row means the scores of the Python tracker carry
   over to the faster versions without a new evaluation.

## 9. Next steps

Camera and radar as ROS 2 nodes (GPU in Docker); the C++ tracker as a ROS 2
node; edge deployment on a Jetson Orin Nano Super with TensorRT; fewer
identity switches; a moving ego vehicle; the timing methods (C1, B2, C5) on
the CARLA sensor pipeline.

## References

- Y. Bar-Shalom, "Update with out-of-sequence measurements in tracking: exact
  solution", *IEEE Trans. Aerospace and Electronic Systems*, 38(3), 2002.
  doi:10.1109/TAES.2002.1039398
- K. Bernardin, R. Stiefelhagen, "Evaluating multiple object tracking
  performance: the CLEAR MOT metrics", *EURASIP Journal on Image and Video
  Processing*, 2008. doi:10.1155/2008/246309
- A. Dosovitskiy et al., "CARLA: An open urban driving simulator", *CoRL*, 2017.
- Z. Ge, S. Liu, F. Wang, Z. Li, J. Sun, "YOLOX: Exceeding YOLO series in
  2021", arXiv:2107.08430, 2021.
- R. Jonker, A. Volgenant, "A shortest augmenting path algorithm for dense
  and sparse linear assignment problems", *Computing*, 38, 1987.
  doi:10.1007/BF02278710
- R. K. Mehra, "On the identification of variances and adaptive Kalman
  filtering", *IEEE Trans. Automatic Control*, 15(2), 1970.
  doi:10.1109/TAC.1970.1099422
- E. Ristani, F. Solera, R. Zou, R. Cucchiara, C. Tomasi, "Performance
  measures and a data set for multi-target, multi-camera tracking", *ECCV
  Workshops*, 2016. doi:10.1007/978-3-319-48881-3_2
- C. Veibäck, G. Hendeby, F. Gustafsson, "Uncertain timestamps in linear state
  estimation", *IEEE Trans. Aerospace and Electronic Systems*, 2018.
  doi:10.1109/TAES.2018.2869648
