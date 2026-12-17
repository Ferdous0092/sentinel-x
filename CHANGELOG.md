# Changelog

## v1.0.1 (2026-12-17)

Documentation review; no change to any result.

- Corrected statements in the README and the technical report: parity is to
  about 1e-14 m (not bit-level); 686 of 687 camera boxes match after the
  speed work; clock-fault false flags are 0.7 % when the camera is also
  noisy, with the threshold set on the same seeds; dev scores were
  optimistic for the lidar detector, not for the camera and radar. The
  README now says that MOTA counts every car within 60 m, also hidden ones,
  and how to download the YOLOX-S model.
- Explainers rewritten as design notes; corrected the identity-switch
  description (a car that reappears on a new track counts as an IDSW) and
  the `report_misses` description.
- Updated `docs/roadmap.md`, `docs/requirements.md`, `docs/audit-plan.md`
  (status per item), `environment/README.md` and `THIRD_PARTY_NOTICES.md`.
  ADR-0005 accepted with the final names; new ADRs 0008 to 0011 (camera
  detector, tracker and test protocol, ROS 2 Lyrical in Docker, C++ parity).
- `sentinel_x.seeds`: one list of dev seeds and used test seeds, used by the
  example scripts. `fuse_detections.py` loses its unused `--final` flag.
- `MultiTargetTracker(keep_history=..., keep_finished=...)`; the ROS 2
  tracker node turns both off and keeps at most 100,000 callback times, so
  memory stays bounded in long runs. Tracking output is unchanged (tested).
- Version 1.0.1 (Python package, ROS 2 package, C++ project).

## v1.0.0 (2026-12-17)

First complete version: no new algorithms, presentation only.

- README: summary, key-results table, Docker and Python quickstart, tech
  stack, roadmap of next steps; badges for release and license.
- `docs/technical-report.md`: the whole project in one document (problem,
  system, methods, evaluation protocol, results, limitations, lessons).
- Author name in `pyproject.toml`: Soaib Ferdous. Version 1.0.0 (also the
  ROS 2 package).

## v0.3.0 (2026-12-16)

C++ and speed: the tracker ported to C++17 with exact parity, the whole
v0.2 pipeline at 10 Hz on a laptop GPU (TensorRT fp16), and the lidar
pipeline as ROS 2 nodes in a Docker image. README results 10-12.

- v0.3a step 1: C++17 core in `cpp/` (CMake, Eigen, GoogleTest,
  clang-format): constant-velocity EKF (`transition`, `process_noise`,
  `predict`, `update`) checked against the Python numbers; new CI job `cpp`
  (build with warnings as errors, format check, tests). Explainer:
  `docs/explainers/v03a-cpp-core.md`.
- v0.3a step 2: C++ Hungarian algorithm (same tie-breaking as Python,
  checked against brute force) and multi-target tracker (T13c rules, lidar
  only), command-line tool `track_detections`, parity tests: C++ tests
  compare with tracks written by the Python tracker
  (`cpp/tests/fixtures/`, `sentinel_x.parity`, `tests/test_parity_fixture.py`);
  `examples/export_detections.py` + `examples/compare_parity.py` do the same
  on CARLA runs. Result (`docs/results/v03a-cpp-parity.md`): identical
  tracks on dev runs 1, 4, 5 (same IDs in all 10,389 rows, differences
  below 1.5e-14 m, same MOTA/IDF1/IDSW); tracker about 130x faster in C++
  (12-17 us vs 1.6-2.3 ms per frame).
- v0.3b speed work: `examples/time_pipeline.py` (per-stage timing),
  YOLOX on the GPU via ONNX Runtime CUDA / TensorRT fp16
  (`sentinel_x.camera_detection.PROVIDERS`, extras `camera-gpu` and
  `camera-fast`), OpenCV resize + PNG reading (`letterbox(resize="opencv",
  bgr=True)`), post-processing skips candidates below the threshold before
  decoding (same result), separable numpy resize.
  `examples/compare_detectors.py` checks that a faster setup finds the same
  cars. Result (`docs/results/v03b-speed.md`): 402 -> 77 ms per frame on run1
  (74-78 ms on dev runs 1, 4, 5, p95 81-86 ms; 27-33 ms without PNG
  decoding) at 10 Hz on a laptop RTX 5060; detections unchanged (686 of 687
  boxes paired, IoU 0.998). Not hard real-time. Explainer:
  `docs/explainers/v03b-speed.md`.

- v0.3c ROS 2 + Docker: ROS 2 package `ros2/sentinel_x_ros` (ROS 2 Lyrical
  Luth) with nodes `replay` (CARLA recording -> `/lidar/points`),
  `lidar_detector` (-> `/detections`) and `tracker` (-> `/tracks` markers,
  optional parity track file), launch file `pipeline.launch.py`;
  `Dockerfile` + `.dockerignore` (image from `ros:lyrical-ros-base`), new CI
  job `docker` (build, ROS package tests, Python suite inside the image).
  `parity.track_line`; `examples/compare_parity.py --other ros`. Result
  (`docs/results/v03c-ros2-docker.md`): ROS 2 tracks identical to the
  offline tracker on dev runs 1, 4, 5 (same IDs, same MOTA/IDF1/IDSW, no
  frame lost); node callbacks 1.4-1.5 ms (detector) and 2.2-2.7 ms
  (tracker) per frame. Explainer: `docs/explainers/v03c-ros2-docker.md`.

## v0.2.0 (2026-12-16)

Real CARLA sensors: lidar, four cameras and radar from a roadside pole,
detectors for each, camera-lidar fusion, a multi-target tracker without
oracle association, and radar range rate in the tracker. README results 6-9.

- Demo video: `examples/demo_video.py` (bird's-eye view with lidar, true
  cars, radar detections and tracks, plus the four cameras with YOLOX boxes
  and projected tracks; MP4 + README still `docs/figures/v02_demo.png`).
  New optional extra `video` (imageio-ffmpeg).
- README rewritten for v0.2 (status, results 6-9, Part 2 limitations,
  reproduce commands, layout, roadmap). Version 0.2.0.
- T15b radar range rate as an extra EKF update (`sentinel_x.radar_tracking`):
  radar detections are paired with existing tracks (3-D gate on position and
  speed) and update only the range rate h = (d . v) / |d| (EKF with
  Jacobian); the radar does not start tracks. `examples/radar_tracking.py`
  compares lidar only with radar at 10 and 20 Hz, adding the track velocity
  error (RMSE) to MOTA/IDF1.
  Result (`docs/results/t15b-radar-tracking.md`): radar 10 Hz chosen on dev;
  test seeds 16-18 (once): velocity error of cars in the radar view
  1.96 -> 1.45 m/s (-26 %, 3/3 runs), all cars 1.48 -> 1.42 m/s,
  MOTA/IDF1 unchanged (53.2 -> 53.4 %, 64.1 -> 64.6 %).
- T15a radar detector (`sentinel_x.radar_detection`): Doppler filter
  (the pole is static, so the static world has zero radial velocity),
  range/height limits and single-linkage clustering on position and speed;
  `examples/radar_detections.py` scores it on dev runs (empty-street
  clutter, recall by distance, precision, position errors, CARLA velocity
  sign, range-rate error). Explainer: `docs/explainers/t15-radar.md`.
  Dev result (`docs/results/t15a-radar-detector.md`): zero clutter after the
  Doppler filter, range-rate error 0.34 m/s, but recall only 18.7 % and
  position error 1-1.5 m, so radar is used for speed, not position.
- T14c camera-lidar fusion at the detection level (`sentinel_x.fusion`):
  lidar boxes projected into each camera and matched to YOLOX boxes
  (Hungarian on IoU), camera class added to matched lidar detections,
  optional ghost filter and camera-only detections with flat-ground ranging;
  `MultiTargetTracker.step(..., noise=...)` takes per-detection radial noise.
  `examples/fuse_detections.py` compares five inputs to the same tracker.
  Explainer: `docs/explainers/t14c-camera-lidar-fusion.md`. Dev result:
  class labels on 62-73 % of tracks with unchanged tracking; camera-only
  detections and the ghost filter did not raise mean MOTA and are off
  (`docs/results/t14c-camera-lidar-fusion.md`).
- T14b camera detector: `sentinel_x.camera_detection` (YOLOX-S ONNX in ONNX
  Runtime; own letterbox, decoding, class-agnostic NMS and IoU in numpy;
  vehicle classes only), optional extra `camera`;
  `examples/camera_detections.py` scores it against the projected true
  boxes (recall by distance at IoU 0.5 and 0.3, false and parked-car
  detections). Explainer: `docs/explainers/t14b-yolox-camera-detector.md`.
  Dev runs 1, 4, 5: mean recall 84.5 % at IoU 0.5
  (`docs/results/t14b-camera-detector.md`); test seeds 13-15 (scored once):
  86.1 %.
- T14a camera geometry: `sentinel_x.carla_sensors.Camera` (pinhole
  projection rig frame -> pixels, `box_rect` for a car's 2-D image box),
  `from_rig` (inverse of `to_rig`), `TruthBox.height` and `corners_3d`;
  `examples/view_camera_projection.py` overlays true boxes and lidar on a
  CARLA image and checks the boxes against an empty-street image.
  Explainer: `docs/explainers/t14a-camera-projection.md`.
  Four cameras (front, right, back, left; `--cameras 4`, new default of
  `scripts/carla_record_sensors.py`) so the cameras see all around like
  the lidar; `SensorRun.camera_names`, `SensorFrame.camera_paths`,
  `SensorRun.camera(name)`. Old one-camera recordings still load.
- T13d identity metric: `ClearMot` now also reports IDF1, ID recall and ID
  precision (Ristani et al., 2016) from the same updates, with a
  whole-run Hungarian pairing of true cars and tracks
  (`ClearMot.identity_pairs`). Printed by `examples/carla_mot.py` and,
  paired for both frozen trackers, by `examples/compare_trackers.py`.
  Explainer: `docs/explainers/t13d-idf1.md`. Paired on test seeds 7-12:
  T13c vs T13b tracker IDF1 +9.4 points on 6 of 6 runs, despite more
  identity switches on 4 of 6 (`docs/results/t13d-idf1.md`).
- T11 CARLA sensor recording: `scripts/carla_record_sensors.py` records
  lidar, radar and camera from a 4 m roadside pole plus true car boxes;
  `sentinel_x.carla_sensors` converts them into the rig frame;
  `examples/view_sensor_frame.py` overlays the true boxes on the lidar points.
- T12 lidar car detection (`sentinel_x.lidar_detection`): height and range
  filter, optional background removal learned from an empty-street
  recording (`--vehicles 0`), grid clustering, PCA box fit with car-size
  limits;
  `examples/lidar_detections.py` measures recall, precision and position
  error against the true boxes.
- T13 multi-target tracking without oracle (`sentinel_x.mot`): Mahalanobis
  gating, Hungarian assignment (`sentinel_x.association`, numpy only),
  tentative/confirmed tracks with coasting, line-of-sight lidar noise with
  bias correction, CLEAR MOT metrics; `examples/carla_mot.py`.
- T13c tracker: coast up to 1.5 s internally (`max_misses=15`), report
  only tracks with a recent detection (`report_misses=1`), second matching
  round within 3 m for lost tracks (`second_gate_m`); `MotTrack.last_detection`.
  Chosen on dev runs: mean MOTA 64.7 % -> 68.1 %
  (`docs/results/t13c-tracker-tuning.md`). Scripts:
  `examples/diagnose_tracker.py`, `examples/tune_tracker.py`. Paired test on
  seeds 7-12: +4.0 MOTA points on 6 of 6 runs, fewer ghosts, more identity
  switches on 4 of 6 (`examples/compare_trackers.py`).
- T13b lidar detector fix: heights are now measured from the road
  (`ground_z`, `estimate_ground_z`; the road is 0.6 m below the rig origin on
  Town10), grid cell 0.75 m, max length 14 m (buses, trucks), min points 3,
  optional finer background grid. Chosen on dev runs 1, 4, 5: mean MOTA
  31 % -> 65 % (`docs/results/t13b-detector-tuning.md`). Diagnosis and
  tuning scripts: `examples/diagnose_ghosts.py`, `examples/tune_detector.py`.
- Audit A1: trackers take a target id per event instead of a truth record;
  the oracle association lives in `sentinel_x.oracle` and is built outside
  the tracker. `tests/test_truth_isolation.py` guards the tracker modules.
  v0.1 results unchanged.
- Audit A8: `B1Tracker(adapt_sensor_noise_only=True)` lets B2 scale only the
  sensor's own noise (R = k R_sensor + R_timing). Off by default.

## v0.1.1 (2026-12-15)

- T10 C5 clock-fault isolation (`sentinel_x.fault_isolation`): estimates each
  sensor's clock offset from innovations along the target's velocity,
  compares it with the median of all sensors, flags and corrects the faulty
  one. Detects 92 to 98 % of 40 ms clock faults with no false flags on clean
  or noise-degraded data; 3 to 11 % lower error than B3+C1+B2 under clock
  faults. Weak on slow drift and on combined faults (see README).
- `examples/isolate_faults.py` writes `docs/results/t10-isolation.md` with a
  run manifest; `examples/carla_isolation.py` checks false alarms on CARLA
  motion.

## v0.1.0 (2026-12-15)

First release: a tested Python core for timing-aware tracking, a synthetic
benchmark and a first replay of real CARLA traffic. Results and limitations are
in the [README](README.md).

- T00 Repository foundation: decision log, requirements, hygiene check, CI on
  Linux and Windows.
- T01 Machine preflight and pinned Python environment.
- T02 Measurement event schema: integer-nanosecond times, truth kept out of the
  events, JSONL round trip.
- T03 Synthetic simulator: constant-velocity targets, lidar/camera/radar
  models, latency, timestamp jitter, clock-offset and noise faults.
- T04 Constant-velocity EKF (position and range-bearing updates) and tracker B1.
- T05 Fixed-lag reorder buffer B3 and current-time scoring.
- T06 C1 timestamp-uncertainty covariance and the constant-inflation baseline.
- T07 Innovation-adaptive noise B2 and the fault pilot with a run manifest.
- T08 CARLA 0.9.16 recorder and replay of recorded traffic through the trackers.
- T09 README with results and limitations, figures, this changelog.
