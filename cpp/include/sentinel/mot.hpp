// Multi-target tracker: C++ version of MultiTargetTracker in
// src/sentinel_x/mot.py (T13/T13c), lidar detections only.
//
// Every frame: predict all tracks, gate track/detection pairs by
// Mahalanobis distance, assign with the Hungarian algorithm, a second
// looser round in metres for confirmed tracks that got nothing, update,
// then manage tracks (confirm after confirm_hits, delete after misses)
// and start new tracks from unused detections.
#pragma once

#include <Eigen/Dense>
#include <optional>
#include <vector>

#include "sentinel/ekf.hpp"

namespace sentinel {

struct MotConfig {
  double q = 1.0;
  double gate = 9.21;  // chi-square, 2 dof, 99 %
  int confirm_hits = 3;
  int tentative_misses = 2;
  int max_misses = 15;
  double init_velocity_std = 10.0;
  double radial_std = 0.45;
  double sideways_std = 0.30;
  double radial_bias = 0.4;  // detections are this much too close to the sensor
  std::optional<int> report_misses = 1;
  std::optional<double> second_gate_m = 3.0;
};

struct Track {
  int id = 0;
  double t = 0.0;
  Belief belief;
  int hits = 1;
  int misses = 0;
  bool confirmed = false;
  int last_detection = -1;  // detection index used this frame, -1 if the track coasted
};

// A bias-corrected position measurement and its covariance.
struct Measurement {
  Eigen::Vector2d z;
  Eigen::Matrix2d R;
};

class MultiTargetTracker {
 public:
  explicit MultiTargetTracker(MotConfig config = MotConfig{}) : config_(config) {}

  // Detection (x, y) -> bias-corrected position and R rotated to the line of sight.
  Measurement measurement(const Eigen::Vector2d& z) const;

  // Process one frame of detections at time t; returns the confirmed tracks to report.
  std::vector<Track> step(double t, const std::vector<Eigen::Vector2d>& detections);

  const std::vector<Track>& tracks() const { return tracks_; }
  const MotConfig& config() const { return config_; }

 private:
  std::vector<std::pair<int, int>> second_round(const std::vector<std::pair<int, int>>& pairs,
                                                const std::vector<Measurement>& meas) const;

  MotConfig config_;
  std::vector<Track> tracks_;
  int next_id_ = 1;
};

}  // namespace sentinel
