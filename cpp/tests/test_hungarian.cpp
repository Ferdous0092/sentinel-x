#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

#include "sentinel/hungarian.hpp"

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Brute force: try every assignment of rows to distinct columns (small sizes only),
// maximise the number of finite pairs first, then minimise their total cost.
std::pair<int, double> brute_force(const Eigen::MatrixXd& c) {
  const int n = static_cast<int>(std::max(c.rows(), c.cols()));
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  int best_count = -1;
  double best_cost = kInf;
  do {
    int count = 0;
    double total = 0.0;
    for (int i = 0; i < c.rows(); ++i)
      if (perm[i] < c.cols() && std::isfinite(c(i, perm[i]))) {
        ++count;
        total += c(i, perm[i]);
      }
    if (count > best_count || (count == best_count && total < best_cost - 1e-12)) {
      best_count = count;
      best_cost = total;
    }
  } while (std::next_permutation(perm.begin(), perm.end()));
  return {best_count, best_cost};
}

TEST(Hungarian, SimpleSquare) {
  Eigen::MatrixXd c(3, 3);
  c << 4, 1, 3, 2, 0, 5, 3, 2, 2;
  const auto pairs = sentinel::hungarian(c);
  const std::vector<std::pair<int, int>> expected{{0, 1}, {1, 0}, {2, 2}};
  EXPECT_EQ(pairs, expected);
}

TEST(Hungarian, ForbiddenCellsAreNeverUsed) {
  Eigen::MatrixXd c(2, 2);
  c << 1, kInf, kInf, kInf;
  const auto pairs = sentinel::hungarian(c);
  const std::vector<std::pair<int, int>> expected{{0, 0}};
  EXPECT_EQ(pairs, expected);
}

TEST(Hungarian, EmptyAndAllForbidden) {
  EXPECT_TRUE(sentinel::hungarian(Eigen::MatrixXd(0, 3)).empty());
  EXPECT_TRUE(sentinel::hungarian(Eigen::MatrixXd::Constant(2, 2, kInf)).empty());
}

TEST(Hungarian, MatchesBruteForceOnRandomRectangles) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> value(0.0, 10.0);
  std::uniform_int_distribution<int> size(1, 5);
  for (int trial = 0; trial < 300; ++trial) {
    Eigen::MatrixXd c(size(rng), size(rng));
    for (int i = 0; i < c.rows(); ++i)
      for (int j = 0; j < c.cols(); ++j) c(i, j) = value(rng) < 3.0 ? kInf : value(rng);
    const auto pairs = sentinel::hungarian(c);
    double total = 0.0;
    for (const auto& [i, j] : pairs) {
      ASSERT_TRUE(std::isfinite(c(i, j)));
      total += c(i, j);
    }
    const auto [count, best] = brute_force(c);
    EXPECT_EQ(static_cast<int>(pairs.size()), count) << "trial " << trial;
    EXPECT_NEAR(total, best, 1e-9) << "trial " << trial;
  }
}

}  // namespace
