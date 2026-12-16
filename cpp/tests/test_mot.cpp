#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

#include "sentinel/mot.hpp"

namespace {

using sentinel::MultiTargetTracker;

struct Row {
  double t;
  int id;
  double x, y, vx, vy;
};

TEST(Mot, OneCarIsConfirmedAfterThreeHits) {
  MultiTargetTracker tracker;
  for (int k = 0; k < 3; ++k) {
    const double t = 0.1 * k;
    const auto reported = tracker.step(t, {Eigen::Vector2d(20.0 + 8.0 * t, 5.0)});
    EXPECT_EQ(reported.size(), k < 2 ? 0u : 1u) << "frame " << k;
  }
  EXPECT_EQ(tracker.tracks().size(), 1u);
  EXPECT_EQ(tracker.tracks()[0].id, 1);
}

TEST(Mot, FalseDetectionDiesAfterTwoMisses) {
  MultiTargetTracker tracker;
  tracker.step(0.0, {Eigen::Vector2d(10.0, 10.0)});
  tracker.step(0.1, {});
  EXPECT_EQ(tracker.tracks().size(), 1u);
  tracker.step(0.2, {});
  EXPECT_TRUE(tracker.tracks().empty());
}

TEST(Mot, MeasurementIsMovedOutwardsAndRotated) {
  MultiTargetTracker tracker;
  const auto m = tracker.measurement(Eigen::Vector2d(0.0, 10.0));
  EXPECT_NEAR(m.z(1), 10.4, 1e-12);            // radial bias 0.4 m outwards
  EXPECT_NEAR(m.R(1, 1), 0.45 * 0.45, 1e-12);  // radial = y here
  EXPECT_NEAR(m.R(0, 0), 0.30 * 0.30, 1e-12);  // sideways = x
}

// The Python tracker wrote these files (see tests/fixtures/README.md); the C++
// tracker must report the same tracks with the same IDs and states.
TEST(Mot, SameTracksAsPythonOnSyntheticScenario) {
  const std::string dir = SENTINEL_TEST_DATA;
  std::ifstream dets_in(dir + "/synthetic_detections.txt");
  std::ifstream tracks_in(dir + "/synthetic_tracks_python.txt");
  ASSERT_TRUE(dets_in && tracks_in);

  MultiTargetTracker tracker;
  std::vector<Row> cpp_rows;
  std::string line;
  while (std::getline(dets_in, line)) {
    std::istringstream ss(line);
    double t = 0;
    int n = 0;
    ss >> t >> n;
    std::vector<Eigen::Vector2d> dets;
    for (int k = 0; k < n; ++k) {
      double x = 0, y = 0;
      ss >> x >> y;
      dets.emplace_back(x, y);
    }
    for (const auto& trk : tracker.step(t, dets))
      cpp_rows.push_back(
          {t, trk.id, trk.belief.x(0), trk.belief.x(1), trk.belief.x(2), trk.belief.x(3)});
  }
  std::vector<Row> py_rows;
  Row r{};
  while (tracks_in >> r.t >> r.id >> r.x >> r.y >> r.vx >> r.vy) py_rows.push_back(r);

  ASSERT_EQ(cpp_rows.size(), py_rows.size());
  for (size_t k = 0; k < py_rows.size(); ++k) {
    EXPECT_EQ(cpp_rows[k].id, py_rows[k].id) << "row " << k;
    EXPECT_NEAR(cpp_rows[k].t, py_rows[k].t, 1e-12);
    EXPECT_NEAR(cpp_rows[k].x, py_rows[k].x, 1e-9) << "row " << k;
    EXPECT_NEAR(cpp_rows[k].y, py_rows[k].y, 1e-9) << "row " << k;
    EXPECT_NEAR(cpp_rows[k].vx, py_rows[k].vx, 1e-9) << "row " << k;
    EXPECT_NEAR(cpp_rows[k].vy, py_rows[k].vy, 1e-9) << "row " << k;
  }
}

}  // namespace
