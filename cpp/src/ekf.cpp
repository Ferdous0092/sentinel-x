#include "sentinel/ekf.hpp"

#include <stdexcept>

namespace sentinel {

Cov transition(double dt) {
  Cov F = Cov::Identity();
  F(0, 2) = dt;
  F(1, 3) = dt;
  return F;
}

Cov process_noise(double dt, double q) {
  if (q < 0) throw std::invalid_argument("process noise density q must be >= 0");
  if (dt < 0) throw std::invalid_argument("dt must be >= 0 for process noise");
  const double a = q * dt * dt * dt / 3.0;  // position variance
  const double b = q * dt * dt / 2.0;       // position-velocity covariance
  const double c = q * dt;                  // velocity variance
  Cov Q = Cov::Zero();
  for (int axis = 0; axis < 2; ++axis) {  // x axis: indices 0, 2; y axis: 1, 3
    Q(axis, axis) = a;
    Q(axis, axis + 2) = b;
    Q(axis + 2, axis) = b;
    Q(axis + 2, axis + 2) = c;
  }
  return Q;
}

Belief predict(const Belief& b, double dt, double q) {
  const Cov F = transition(dt);
  const Cov Q = process_noise(dt, q);
  return Belief{F * b.x, F * b.P * F.transpose() + Q};
}

UpdateResult update(const Belief& b, const Eigen::VectorXd& z, const Eigen::VectorXd& z_pred,
                    const Eigen::MatrixXd& H, const Eigen::MatrixXd& R) {
  const Eigen::VectorXd y = z - z_pred;
  const Eigen::MatrixXd S = H * b.P * H.transpose() + R;
  const Eigen::MatrixXd S_inv = S.inverse();  // S is tiny (2 x 2 or 3 x 3)
  const Eigen::MatrixXd K = b.P * H.transpose() * S_inv;
  const Eigen::MatrixXd I_KH = Eigen::Matrix4d::Identity() - K * H;
  Belief out;
  out.x = b.x + K * y;
  out.P = I_KH * b.P * I_KH.transpose() + K * R * K.transpose();
  const double nis = y.dot(S_inv * y);
  return {out, nis};
}

}  // namespace sentinel
