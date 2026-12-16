#include "sentinel/hungarian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sentinel {

std::vector<std::pair<int, int>> hungarian(const Eigen::MatrixXd& cost) {
  const int n_rows = static_cast<int>(cost.rows());
  const int n_cols = static_cast<int>(cost.cols());
  std::vector<std::pair<int, int>> pairs;
  if (n_rows == 0 || n_cols == 0) return pairs;

  // Largest finite |cost|; forbidden and padding cells get a cost larger than
  // any finite solution, so they are only used when nothing else is possible.
  double max_abs = -1.0;
  for (int i = 0; i < n_rows; ++i)
    for (int j = 0; j < n_cols; ++j)
      if (std::isfinite(cost(i, j))) max_abs = std::max(max_abs, std::abs(cost(i, j)));
  if (max_abs < 0) return pairs;  // nothing finite
  const double big = (max_abs + 1.0) * (n_rows + n_cols + 1);
  const int n = std::max(n_rows, n_cols);
  Eigen::MatrixXd a = Eigen::MatrixXd::Constant(n, n, big);
  for (int i = 0; i < n_rows; ++i)
    for (int j = 0; j < n_cols; ++j)
      if (std::isfinite(cost(i, j))) a(i, j) = cost(i, j);

  const double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0.0), v(n + 1, 0.0);  // row / column potentials
  std::vector<int> p(n + 1, 0);    // p[j] = row matched to column j (1-based, 0 = none)
  std::vector<int> way(n + 1, 0);  // previous column on the augmenting path
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(n + 1, kInf);
    std::vector<bool> used(n + 1, false);
    while (true) {
      used[j0] = true;
      const int i0 = p[j0];
      for (int j = 1; j <= n; ++j) {
        if (used[j]) continue;
        const double cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
      }
      int j1 = 0;
      double delta = kInf;
      for (int j = 1; j <= n; ++j) {  // first free column with the smallest minv
        if (!used[j] && minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= n; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
      if (p[j0] == 0) break;
    }
    while (j0 != 0) {  // flip the augmenting path
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    }
  }

  for (int j = 1; j <= n; ++j) {
    const int i = p[j] - 1;
    const int col = j - 1;
    if (i < n_rows && col < n_cols && std::isfinite(cost(i, col))) pairs.emplace_back(i, col);
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

}  // namespace sentinel
