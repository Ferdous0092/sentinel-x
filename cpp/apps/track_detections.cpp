// Run the C++ multi-target tracker on a detections file (v0.3a parity test).
//
//   track_detections <detections.txt> <tracks.txt>
//
// Input, one line per lidar frame (written by examples/export_detections.py):
//   t n x1 y1 x2 y2 ... xn yn
// Output, one line per reported track per frame (same format as the Python
// side, so examples/compare_parity.py can compare them):
//   t track_id x y vx vy
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "sentinel/mot.hpp"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: track_detections <detections.txt> <tracks.txt>\n";
    return 2;
  }
  std::ifstream in(argv[1]);
  if (!in) {
    std::cerr << "cannot read " << argv[1] << "\n";
    return 1;
  }
  struct Frame {
    double t;
    std::vector<Eigen::Vector2d> dets;
  };
  std::vector<Frame> frames;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    Frame f;
    int n = 0;
    ss >> f.t >> n;
    for (int k = 0; k < n; ++k) {
      double x = 0, y = 0;
      ss >> x >> y;
      f.dets.emplace_back(x, y);
    }
    if (!ss) {
      std::cerr << "bad line: " << line << "\n";
      return 1;
    }
    frames.push_back(std::move(f));
  }

  sentinel::MultiTargetTracker tracker;
  std::vector<std::vector<sentinel::Track>> reported;
  reported.reserve(frames.size());
  const auto start = std::chrono::steady_clock::now();
  for (const auto& f : frames) reported.push_back(tracker.step(f.t, f.dets));
  const auto stop = std::chrono::steady_clock::now();

  FILE* out = std::fopen(argv[2], "w");
  if (out == nullptr) {
    std::cerr << "cannot write " << argv[2] << "\n";
    return 1;
  }
  size_t rows = 0;
  for (size_t k = 0; k < frames.size(); ++k)
    for (const auto& trk : reported[k]) {
      const auto& x = trk.belief.x;
      std::fprintf(out, "%.17g %d %.17g %.17g %.17g %.17g\n", frames[k].t, trk.id, x(0), x(1), x(2),
                   x(3));
      ++rows;
    }
  std::fclose(out);
  const double us = std::chrono::duration<double, std::micro>(stop - start).count();
  std::printf("%zu frames, %zu track rows, tracker time %.1f ms (%.1f us per frame)\n",
              frames.size(), rows, us / 1000.0, frames.empty() ? 0.0 : us / frames.size());
  return 0;
}
