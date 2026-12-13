// conformal_nav_cli GRID.txt ax ay bx by [shorten_clearance]
// GRID.txt: "W H res origin_x origin_y" then H rows (row i along +y) of W 0/1 values.
// Prints "ok length clearance n_candidates ms" and the path (x y per line).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>

#include "conformal_nav_planner/core.hpp"

int main(int argc, char ** argv)
{
  if (argc < 6) {
    std::cerr << "usage: " << argv[0] << " GRID.txt ax ay bx by\n";
    return 2;
  }
  std::ifstream in(argv[1]);
  conformal_nav::Grid g;
  double ox, oy;
  if (!(in >> g.W >> g.H >> g.res >> ox >> oy)) {
    std::cerr << "bad grid header\n";
    return 2;
  }
  g.origin = {ox, oy};
  g.occ.resize(static_cast<size_t>(g.W) * g.H);
  for (auto & c : g.occ) {
    int v;
    in >> v;
    c = static_cast<uint8_t>(v != 0);
  }
  conformal_nav::cd A(std::atof(argv[2]), std::atof(argv[3]));
  conformal_nav::cd B(std::atof(argv[4]), std::atof(argv[5]));
  auto t0 = std::chrono::steady_clock::now();
  conformal_nav::PlannerParams prm;
  prm.shorten = argc > 6 ? std::atof(argv[6]) : 0.0;
  auto c = conformal_nav::PanelPlanner(prm).plan(g, A, B);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const auto & best = c.front();
  std::printf("%d %.6f %.6f %zu %.3f\n", best.ok ? 1 : 0, best.length, best.clearance, c.size(), ms);
  for (const auto & z : best.path) {std::printf("%.6f %.6f\n", z.real(), z.imag());}
  return best.ok ? 0 : 1;
}
