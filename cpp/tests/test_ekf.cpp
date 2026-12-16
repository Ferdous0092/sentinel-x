// Reference numbers come from the Python implementation (src/sentinel_x/ekf.py):
//   x = [1, 2, 3, -1], P = diag(0.5, 0.4, 2.0, 1.5) with P[0,2] = P[2,0] = 0.1,
//   predict(dt = 0.1, q = 1.0), then a position update z = [1.5, 1.7],
//   R = diag(0.09, 0.04).
#include <gtest/gtest.h>

#include <stdexcept>

#include "sentinel/ekf.hpp"

namespace {

using sentinel::Belief;
using sentinel::Cov;
using sentinel::State;

constexpr double kTol = 1e-12;

Belief start() {
  Belief b;
  b.x << 1.0, 2.0, 3.0, -1.0;
  b.P = Cov::Zero();
  b.P.diagonal() << 0.5, 0.4, 2.0, 1.5;
  b.P(0, 2) = b.P(2, 0) = 0.1;
  return b;
}

Cov predicted_P() {
  Cov P = Cov::Zero();
  P(0, 0) = 0.5403333333333333;
  P(1, 1) = 0.4153333333333334;
  P(2, 2) = 2.1;
  P(3, 3) = 1.6;
  P(0, 2) = P(2, 0) = 0.30500000000000005;
  P(1, 3) = P(3, 1) = 0.15500000000000003;
  return P;
}

TEST(Transition, MovesPositionByVelocity) {
  const Cov F = sentinel::transition(0.5);
  State x;
  x << 1.0, 2.0, 4.0, -2.0;
  const State moved = F * x;
  EXPECT_DOUBLE_EQ(moved(0), 3.0);
  EXPECT_DOUBLE_EQ(moved(1), 1.0);
  EXPECT_DOUBLE_EQ(moved(2), 4.0);
  EXPECT_DOUBLE_EQ(moved(3), -2.0);
}

TEST(ProcessNoise, MatchesPythonAndRejectsNegativeDt) {
  const Cov Q = sentinel::process_noise(0.1, 1.0);
  EXPECT_NEAR(Q(0, 0), 0.001 / 3.0, kTol);
  EXPECT_NEAR(Q(0, 2), 0.005, kTol);
  EXPECT_NEAR(Q(2, 2), 0.1, kTol);
  EXPECT_NEAR(Q(0, 1), 0.0, kTol);  // x and y axes are independent
  EXPECT_THROW(sentinel::process_noise(-0.1, 1.0), std::invalid_argument);
}

TEST(Predict, MatchesPython) {
  const Belief p = sentinel::predict(start(), 0.1, 1.0);
  State x;
  x << 1.3, 1.9, 3.0, -1.0;
  EXPECT_TRUE(p.x.isApprox(x, kTol)) << p.x.transpose();
  EXPECT_TRUE(p.P.isApprox(predicted_P(), kTol)) << "\n" << p.P;
}

TEST(Predict, ZeroDtChangesNothing) {
  const Belief b = start();
  const Belief p = sentinel::predict(b, 0.0, 1.0);
  EXPECT_TRUE(p.x.isApprox(b.x, kTol));
  EXPECT_TRUE(p.P.isApprox(b.P, kTol));
}

TEST(Update, MatchesPython) {
  Belief b;
  b.x << 1.3, 1.9, 3.0, -1.0;
  b.P = predicted_P();
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(2, 4);
  H(0, 0) = H(1, 1) = 1.0;
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(2, 2);
  R(0, 0) = 0.09;
  R(1, 1) = 0.04;
  Eigen::VectorXd z(2), z_pred(2);
  z << 1.5, 1.7;
  z_pred << 1.3, 1.9;
  const auto [out, nis] = sentinel::update(b, z, z_pred, H, R);
  State x;
  x << 1.4714436805922793, 1.7175695461200584, 3.096774193548387, -1.0680819912152268;
  EXPECT_TRUE(out.x.isApprox(x, kTol)) << out.x.transpose();
  EXPECT_NEAR(out.P(0, 0), 0.07714965626652565, kTol);
  EXPECT_NEAR(out.P(2, 2), 1.9524193548387097, kTol);
  EXPECT_NEAR(out.P(1, 3), 0.01361639824304539, kTol);
  EXPECT_NEAR(nis, 0.1513062181730056, kTol);
}

}  // namespace
