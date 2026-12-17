# Roadmap

What is done, what comes next, and what is kept for later. The README
roadmap is the short version of this page; the CHANGELOG has the details
of every release.

## Done

- **v0.1** (T00 to T10): synthetic timing study. Constant-velocity EKF,
  fixed-lag reorder buffer for out-of-sequence measurements (B3),
  timestamp-uncertainty covariance (C1), innovation-adaptive noise (B2),
  clock-fault isolation (C5), replay of recorded CARLA vehicle motion.
- **v0.2** (T11 to T15): CARLA sensor data from a roadside pole. Lidar
  detection with background removal, multi-target tracking without oracle
  association (CLEAR MOT, IDF1), YOLOX-S on four cameras, camera-lidar
  fusion for class labels, Doppler radar detection and a range-rate update
  in the tracker, demo video. Audit items A1 and A8.
- **v0.3**: C++17 tracker with parity to Python; the v0.2 pipeline at 10 Hz
  on a laptop GPU (ONNX Runtime CUDA, TensorRT fp16); the lidar pipeline as
  ROS 2 Lyrical nodes in a Docker image, with CI.
- **v1.0**: README front page, technical report.

## Next

1. **Fine-tuned camera detector.** Export CARLA images with labels from the
   projected true boxes, fine-tune YOLOX-S, and compare it with the COCO
   weights on fresh test seeds.
2. **Published recording.** One run plus the empty street as a release
   asset, so results 6 to 12 can be checked without CARLA.
3. **More test seeds and confidence intervals** (audit item A10): per-seed
   CSV files and 95 % intervals for every CARLA result.
4. **Motion models.** A constant-turn-rate model (CTRV) or an IMM next to
   constant velocity, to lower the velocity error in turns.
5. **ROS 2 and edge.** Camera and radar as ROS 2 nodes (GPU in Docker), the
   C++ tracker as a ROS 2 node with an RViz view, and TensorRT on a Jetson
   Orin Nano Super with measured FPS and latency.

## Later

- Fewer identity switches; a moving ego vehicle with ego-motion
  compensation (also for the radar Doppler filter).
- The timing methods (C1, B2, C5) on the CARLA sensor pipeline, with
  frame-level shared timestamp errors (audit items A2 to A7).
- Stronger delayed-measurement baselines with bounded memory (A9).
- FMCW-MIMO radar signal processing on synthetic raw data (range-Doppler,
  angle, CFAR), compared with CARLA's radar detections.
- A downstream ADAS function (for example a warning on a tracked object)
  scored at a matched false-warning rate.
- Variational Bayes noise estimation and conformal uncertainty bounds.
