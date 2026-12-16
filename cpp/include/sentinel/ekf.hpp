// Constant-velocity EKF: the C++ version of src/sentinel_x/ekf.py (v0.3a).
//
// State x = [px, py, vx, vy] (metres, m/s), covariance P (4 x 4).
// The Python functions are the reference: tests/test_ekf.cpp checks that
// both give the same numbers.
#pragma once

#include <Eigen/Dense>

namespace sentinel {

using State = Eigen::Vector4d;
using Cov = Eigen::Matrix4d;

// A Gaussian belief about one target.
struct Belief {
  State x;
  Cov P;
};

// Result of an update: the corrected belief and the normalised innovation
// squared (NIS), y^T S^-1 y.
struct UpdateResult {
  Belief belief;
  double nis;
};

// F(dt): position += velocity * dt, velocity unchanged.
Cov transition(double dt);

// Q(dt) for white-noise acceleration with density q (see motion_models.py).
// Throws std::invalid_argument if dt < 0 or q < 0.
Cov process_noise(double dt, double q);

// Prediction over dt seconds: x = F x, P = F P F^T + Q.
Belief predict(const Belief& b, double dt, double q);

// Kalman update with one measurement z (any size m):
//   y = z - z_pred, S = H P H^T + R, K = P H^T S^-1,
//   x = x + K y,  P = (I - K H) P (I - K H)^T + K R K^T  (Joseph form).
UpdateResult update(const Belief& b, const Eigen::VectorXd& z, const Eigen::VectorXd& z_pred,
                    const Eigen::MatrixXd& H, const Eigen::MatrixXd& R);

}  // namespace sentinel
