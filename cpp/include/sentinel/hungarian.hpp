// Optimal assignment (Hungarian algorithm): C++ version of
// src/sentinel_x/association.py. Same algorithm, same tie-breaking, so both
// languages return the same pairs for the same cost matrix.
#pragma once

#include <Eigen/Dense>
#include <utility>
#include <vector>

namespace sentinel {

// Minimum-cost pairs (row, col) of a rectangular cost matrix, sorted by row.
// Entries that are +infinity are forbidden; rows or columns that cannot be
// paired with a finite cost are left out.
std::vector<std::pair<int, int>> hungarian(const Eigen::MatrixXd& cost);

}  // namespace sentinel
