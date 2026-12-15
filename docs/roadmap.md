# Roadmap

The complete hybrid plan stays in scope. Versions say what comes first, not
what is dropped. Each task keeps written acceptance criteria
([requirements.md](requirements.md)); results stay preliminary until the
audit ([audit-plan.md](audit-plan.md)) is closed.

## Done

- **v0.1.0 / v0.1.1** (T00–T10): constant-velocity EKF, out-of-sequence
  handling with a fixed-lag buffer (B3), timestamp-uncertainty covariance
  (C1), innovation-adaptive noise (B2), clock-fault isolation (C5 / H5),
  replay of recorded CARLA motion.
- **T11** CARLA sensor recording: lidar, radar, camera on a roadside pole,
  with true car boxes.
- **T12** Lidar car detection with background removal.

## v0.2: real sensors in CARLA

- **T13** Multi-target tracking from lidar detections: gating, Hungarian
  assignment, track confirmation and deletion, CLEAR MOT scoring. No ground
  truth in the operational path.
- **Audit A1–A10** (see audit-plan.md), before any v0.2 result goes into the
  README.
- **T14** Camera detector (pretrained YOLO), image-to-ground projection with
  the recorded intrinsics and extrinsics, measured inference latency fed
  into the event timestamps.
- **T15** Radar detections: clutter removal (static returns, road surface),
  clustering, range/bearing/Doppler measurements.
- **T16** Multi-sensor fusion of lidar, camera and radar with the
  timing-aware core (B3, C1, C5) on real detections.
- **v0.2 release**: results with confidence intervals, limitations, demo
  video.

## v0.3: engineering stack

- C++ port of the EKF, buffer and tracker, tested against the Python
  reference on the same event logs.
- ROS 2 Jazzy nodes (sensor replay, detector, tracker, visualisation),
  Docker image, CI for the C++ build.
- Measured computational contention: detector and tracker sharing CPU/GPU,
  latency distributions measured on the laptop and fed back into the
  timing models.

## v1.0 and beyond (kept, scheduled later)

- **CUDA and TensorRT**: optimised detector inference, measured speed-up and
  accuracy change.
- **FMCW-MIMO radar signal processing**: synthetic radar raw data (chirps,
  virtual array), range-Doppler and angle processing, CFAR detection,
  compared with CARLA's radar detections.
- **ADAS validation**: scenario-based tests of a downstream function (for
  example a warning on a tracked object), decision-level metrics at a matched
  false-warning rate.
- **Hardware (optional, supervisor approval needed)**: Kria KV260 or Jetson
  for hardware timestamping and on-device inference.
- **Research extensions** from the blueprint: likelihood-fitted quality
  prior and variational Bayes noise estimation (C2), conformal integrity
  bounds (C3), the full benchmark (C4).
