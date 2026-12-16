#include "sentinel/mot.hpp"

#include <cmath>
#include <limits>
#include <set>

#include "sentinel/hungarian.hpp"

namespace sentinel {

namespace {

Eigen::Matrix<double, 2, 4> position_H() {
  Eigen::Matrix<double, 2, 4> H = Eigen::Matrix<double, 2, 4>::Zero();
  H(0, 0) = 1.0;
  H(1, 1) = 1.0;
  return H;
}

}  // namespace

Measurement MultiTargetTracker::measurement(const Eigen::Vector2d& z) const {
  const double r = std::hypot(z(0), z(1));
  const Eigen::Vector2d u = r > 1e-6 ? Eigen::Vector2d(z / r) : Eigen::Vector2d(1.0, 0.0);
  Eigen::Matrix2d rot;
  rot << u(0), -u(1), u(1), u(0);
  const Eigen::Vector2d stds(config_.radial_std * config_.radial_std,
                             config_.sideways_std * config_.sideways_std);
  return {z + config_.radial_bias * u, rot * stds.asDiagonal() * rot.transpose()};
}

std::vector<Track> MultiTargetTracker::step(double t,
                                            const std::vector<Eigen::Vector2d>& detections) {
  const MotConfig& c = config_;
  std::vector<Measurement> meas;
  meas.reserve(detections.size());
  for (const auto& d : detections) meas.push_back(measurement(d));

  for (auto& trk : tracks_) {
    trk.belief = predict(trk.belief, t - trk.t, c.q);
    trk.t = t;
  }

  const double kInf = std::numeric_limits<double>::infinity();
  Eigen::MatrixXd cost = Eigen::MatrixXd::Constant(static_cast<Eigen::Index>(tracks_.size()),
                                                   static_cast<Eigen::Index>(meas.size()), kInf);
  for (size_t i = 0; i < tracks_.size(); ++i) {
    const Belief& b = tracks_[i].belief;
    for (size_t j = 0; j < meas.size(); ++j) {
      const Eigen::Vector2d y = meas[j].z - b.x.head<2>();
      const Eigen::Matrix2d S = b.P.topLeftCorner<2, 2>() + meas[j].R;
      const double d2 = y.dot(S.partialPivLu().solve(y));
      if (d2 <= c.gate) cost(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = d2;
    }
  }
  std::vector<std::pair<int, int>> pairs = hungarian(cost);
  if (c.second_gate_m) {
    const auto extra = second_round(pairs, meas);
    pairs.insert(pairs.end(), extra.begin(), extra.end());
  }

  std::set<int> matched_tracks, matched_dets;
  const Eigen::MatrixXd H = position_H();
  for (const auto& [i, j] : pairs) {
    Track& trk = tracks_[i];
    const Eigen::VectorXd z = meas[j].z;
    const Eigen::VectorXd z_pred = trk.belief.x.head<2>();
    trk.belief = update(trk.belief, z, z_pred, H, meas[j].R).belief;
    trk.hits += 1;
    trk.misses = 0;
    trk.last_detection = j;
    if (trk.hits >= c.confirm_hits) trk.confirmed = true;
    matched_tracks.insert(i);
    matched_dets.insert(j);
  }

  std::vector<Track> survivors;
  for (size_t i = 0; i < tracks_.size(); ++i) {
    Track& trk = tracks_[i];
    if (!matched_tracks.count(static_cast<int>(i))) {
      trk.misses += 1;
      trk.last_detection = -1;
    }
    const int limit = trk.confirmed ? c.max_misses : c.tentative_misses;
    if (trk.misses < limit) survivors.push_back(trk);
  }
  tracks_ = std::move(survivors);

  for (size_t j = 0; j < meas.size(); ++j) {
    if (matched_dets.count(static_cast<int>(j))) continue;
    Track trk;
    trk.id = next_id_++;
    trk.t = t;
    trk.belief.x << meas[j].z(0), meas[j].z(1), 0.0, 0.0;
    trk.belief.P = Cov::Zero();
    trk.belief.P.topLeftCorner<2, 2>() = meas[j].R;
    trk.belief.P.bottomRightCorner<2, 2>() =
        Eigen::Matrix2d::Identity() * (c.init_velocity_std * c.init_velocity_std);
    trk.last_detection = static_cast<int>(j);
    tracks_.push_back(trk);
  }

  std::vector<Track> reported;
  for (const auto& trk : tracks_)
    if (trk.confirmed && (!c.report_misses || trk.misses <= *c.report_misses))
      reported.push_back(trk);
  return reported;
}

std::vector<std::pair<int, int>> MultiTargetTracker::second_round(
    const std::vector<std::pair<int, int>>& pairs, const std::vector<Measurement>& meas) const {
  std::set<int> used_t, used_d;
  for (const auto& [i, j] : pairs) {
    used_t.insert(i);
    used_d.insert(j);
  }
  std::vector<int> rows, cols;
  for (size_t i = 0; i < tracks_.size(); ++i)
    if (tracks_[i].confirmed && !used_t.count(static_cast<int>(i)))
      rows.push_back(static_cast<int>(i));
  for (size_t j = 0; j < meas.size(); ++j)
    if (!used_d.count(static_cast<int>(j))) cols.push_back(static_cast<int>(j));
  if (rows.empty() || cols.empty()) return {};
  Eigen::MatrixXd cost = Eigen::MatrixXd::Constant(static_cast<Eigen::Index>(rows.size()),
                                                   static_cast<Eigen::Index>(cols.size()),
                                                   std::numeric_limits<double>::infinity());
  for (size_t a = 0; a < rows.size(); ++a)
    for (size_t b = 0; b < cols.size(); ++b) {
      const double d = (meas[cols[b]].z - tracks_[rows[a]].belief.x.head<2>()).norm();
      if (d <= *config_.second_gate_m)
        cost(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) = d;
    }
  std::vector<std::pair<int, int>> out;
  for (const auto& [a, b] : hungarian(cost)) out.emplace_back(rows[a], cols[b]);
  return out;
}

}  // namespace sentinel
