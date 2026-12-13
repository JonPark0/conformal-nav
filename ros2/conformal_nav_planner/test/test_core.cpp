#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdio>

#include "conformal_nav_planner/core.hpp"

using conformal_nav::Body;
using conformal_nav::cd;
using conformal_nav::Grid;
using conformal_nav::LineFrameField;
using conformal_nav::PanelPlanner;

namespace
{
// y of the path where x is closest to x0
double y_at(const std::vector<cd> & p, double x0)
{
  size_t k = 0;
  for (size_t i = 0; i < p.size(); ++i) {
    if (std::abs(p[i].real() - x0) < std::abs(p[k].real() - x0)) {k = i;}
  }
  return p[k].imag();
}

// 8 x 4 m room, 5 cm cells, with a disk obstacle at (4, 2) r 0.6
Grid room(bool with_disk = true, bool with_rect = false)
{
  Grid g;
  g.res = 0.05;
  g.W = 160;
  g.H = 80;
  g.occ.assign(g.W * g.H, 0);
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {
      cd c = g.res * cd(j + 0.5, i + 0.5);
      bool wall = i < 2 || j < 2 || i >= g.H - 2 || j >= g.W - 2;
      bool disk = with_disk && std::abs(c - cd(4.0, 2.0)) < 0.6;
      bool rect = with_rect && c.real() > 5.5 && c.real() < 6.0 && c.imag() > 1.0 && c.imag() < 1.8;
      g.occ[i * g.W + j] = wall || disk || rect;
    }
  }
  return g;
}
const cd A(0.5, 2.0), B(7.5, 2.0);
}  // namespace

TEST(Core, FreeSpaceIsStraight)
{
  LineFrameField f({conformal_nav::circle_body(cd(4, 5), 0.5)}, 0.0, 8.0);
  auto t = f.trace({0.0});
  ASSERT_TRUE(t.done);
  for (const cd & z : t.path) {EXPECT_LT(std::abs(z.imag()), 0.1);}
}

TEST(Core, CircleMatchesAnalytic)
{
  // Milne-Thomson circle theorem with circulation: the streamline through the
  // source passes the circle at a height fixed by Gamma; check symmetry and
  // that the sign of Gamma selects the side.
  LineFrameField f({conformal_nav::circle_body(cd(4, 0), 0.8, 64)}, 0.0, 8.0);
  auto up = f.trace({-1.0});
  auto dn = f.trace({1.0});
  ASSERT_TRUE(up.done && dn.done);
  EXPECT_GT(y_at(up.path, 4.0), 0.8);
  EXPECT_LT(y_at(dn.path, 4.0), -0.8);
  EXPECT_NEAR(y_at(up.path, 4.0), -y_at(dn.path, 4.0), 0.02);
}

TEST(Core, LevelSetIsExact)
{
  Grid g = room(true, true);
  auto c = PanelPlanner().plan(g, A, B);
  ASSERT_TRUE(c.front().ok);
  auto bodies = conformal_nav::bodies_from_grid(g, A, 0.25);
  LineFrameField f(bodies, A, B);
  auto S = f.strengths(c.front().gammas);
  const auto & raw = c.front().raw;
  double ref = f.psi(f.to_local(raw[2]), S);
  for (size_t i = 2; i + 2 < raw.size(); ++i) {
    double d = std::remainder(f.psi(f.to_local(raw[i]), S) - ref, 2 * M_PI);
    EXPECT_LT(std::abs(d), 1e-6);
  }
}

TEST(Core, RoomBodiesAndSides)
{
  Grid g = room();
  auto bodies = conformal_nav::bodies_from_grid(g, A, 0.25);
  ASSERT_EQ(bodies.size(), 2u);
  EXPECT_TRUE(bodies[0].outer);
  EXPECT_GT(conformal_nav::polygon_area(bodies[0].v), 0.0);   // outer CCW
  EXPECT_LT(conformal_nav::polygon_area(bodies[1].v), 0.0);   // hole CW
  LineFrameField f(bodies, A, B);
  auto up = f.trace({-1.0});
  auto dn = f.trace({1.0});
  ASSERT_TRUE(up.done && dn.done);
  EXPECT_GT(y_at(up.path, 4.0), 2.6);
  EXPECT_LT(y_at(dn.path, 4.0), 1.4);
}

TEST(Core, PolygonsWithoutGrid)
{
  std::vector<Body> b{conformal_nav::rect_body(3, -0.5, 4, 0.6),
    conformal_nav::circle_body(cd(6, 0.2), 0.5)};
  auto c = PanelPlanner().plan(b, 0.0, 9.0);
  ASSERT_TRUE(c.front().ok);
  EXPECT_GT(c.front().clearance, 0.0);
  EXPECT_NEAR(std::abs(c.front().path.back() - cd(9, 0)), 0.0, 1e-9);
}

TEST(Core, PathAvoidsObstacles)
{
  Grid g = room(true, true);
  auto c = PanelPlanner().plan(g, A, B);
  ASSERT_TRUE(c.front().ok);
  for (const cd & z : c.front().path) {
    int i, j;
    g.to_cell(z, i, j);
    EXPECT_FALSE(g.occupied(i, j));
  }
  EXPECT_LT(c.front().length, 1.3 * std::abs(B - A));
}

TEST(Core, CropKeepsWorldCoordinates)
{
  Grid g = room();
  Grid w = g.crop(10, 20, 60, 120);
  int i, j;
  w.to_cell(cd(4.0, 2.0), i, j);
  EXPECT_TRUE(w.occupied(i, j));
  auto c = PanelPlanner().plan(w, cd(1.5, 2.0), cd(5.5, 2.0));
  EXPECT_TRUE(c.front().ok);
}

TEST(Core, Densify)
{
  std::vector<cd> p;
  for (int i = 0; i <= 20; ++i) {p.emplace_back(0.1 * i, std::sin(0.1 * i));}
  auto q = conformal_nav::densify(p, 0.01);
  EXPECT_NEAR(std::abs(q.front() - p.front()), 0.0, 1e-12);
  EXPECT_NEAR(std::abs(q.back() - p.back()), 0.0, 1e-12);
  for (const cd & z : q) {EXPECT_NEAR(z.imag(), std::sin(z.real()), 2e-3);}
}

TEST(Shorten, SdfSignAndGradient)
{
  Grid g = room();
  conformal_nav::SDF sdf(g);
  cd gr;
  EXPECT_LT(sdf.eval(cd(4.0, 2.0)), -0.4);
  EXPECT_NEAR(sdf.eval(cd(4.0, 3.0), &gr), 0.4, 0.06);
  EXPECT_GT(gr.imag(), 0.8);
  EXPECT_NEAR(sdf.eval(cd(2.0, 2.0)), 1.375, 0.06);   // 1.4 m to the disk edge / walls: min
}

TEST(Shorten, RoomShorterSameSideClear)
{
  Grid g = room();
  conformal_nav::PlannerParams p;
  p.shorten = 0.2;
  auto c = PanelPlanner(p).plan(g, A, B);
  const auto & best = c.front();
  ASSERT_TRUE(best.ok);
  ASSERT_FALSE(best.stream.empty());
  EXPECT_LT(conformal_nav::path_length(best.path), conformal_nav::path_length(best.stream));
  EXPECT_EQ(y_at(best.path, 4.0) > 2.0, y_at(best.stream, 4.0) > 2.0);
  conformal_nav::SDF sdf(g);
  for (const cd & z : conformal_nav::resample(best.path, 0.01)) {
    if (std::abs(z - A) > 0.5 && std::abs(z - B) > 0.5) {EXPECT_GT(sdf.eval(z), 0.2 - 0.1);}
  }
}

TEST(Shorten, NeverCrossesThinWall)
{
  Grid g;
  g.res = 0.05;
  g.W = 160;
  g.H = 80;
  g.occ.assign(g.W * g.H, 0);
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {
      bool wall = i < 2 || j < 2 || i >= g.H - 2 || j >= g.W - 2 || (i >= 10 && j >= 78 && j < 82);
      g.occ[i * g.W + j] = wall;
    }
  }
  std::vector<cd> u;
  for (int k = 0; k < 400; ++k) {u.emplace_back(2.0, 3.0 - 2.6 * k / 399.0);}
  for (int k = 0; k < 400; ++k) {u.emplace_back(2.0 + 3.9 * k / 399.0, 0.4);}
  for (int k = 0; k < 400; ++k) {u.emplace_back(5.9, 0.4 + 2.6 * k / 399.0);}
  conformal_nav::SDF sdf(g);
  auto p = conformal_nav::shorten(u, sdf, 0.15);
  double vmin = 1e9, ymin = 1e9;
  for (const cd & z : conformal_nav::resample(p, 0.01)) {
    vmin = std::min(vmin, sdf.eval(z));
    ymin = std::min(ymin, z.imag());
  }
  EXPECT_GT(vmin, 0.0);
  EXPECT_LT(ymin, 0.5);
  EXPECT_LT(conformal_nav::path_length(p), conformal_nav::path_length(u));
}

TEST(Live, GlobalFactorisationIsExact)
{
  Grid g = room(true, true);
  auto bodies = conformal_nav::bodies_from_grid(g, A, 0.25);
  auto sys = std::make_shared<conformal_nav::PanelSystem>(bodies);
  for (auto [a, b] : {std::pair<cd, cd>{A, B}, std::pair<cd, cd>{cd(1.0, 1.0), cd(7.0, 3.2)}}) {
    LineFrameField ref(bodies, a, b), f(bodies, a, b, sys.get());
    std::vector<double> g0(f.hole_idx().size(), 0.0), g1(f.hole_idx().size(), 1.0);
    for (const auto & gg : {g0, g1}) {
      auto s1 = ref.strengths(gg), s2 = f.strengths(gg);
      double m = 0, d = 0;
      for (size_t j = 0; j < s1.size(); ++j) {m = std::max(m, std::abs(s1[j])); d = std::max(d, std::abs(s1[j] - s2[j]));}
      EXPECT_LT(d, 1e-8 * m);
    }
  }
  std::vector<Body> dyn{conformal_nav::circle_body(cd(2.5, 3.0), 0.3, 16),
    conformal_nav::circle_body(cd(6.8, 2.6), 0.25, 16)};
  auto all = bodies;
  all.insert(all.end(), dyn.begin(), dyn.end());
  conformal_nav::DynamicSystem ds(sys, dyn);
  LineFrameField ref(all, A, B), f(all, A, B, &ds);
  std::vector<double> g1(f.hole_idx().size(), 1.0);
  auto s1 = ref.strengths(g1), s2 = f.strengths(g1);
  double m = 0, d = 0;
  for (size_t j = 0; j < s1.size(); ++j) {m = std::max(m, std::abs(s1[j])); d = std::max(d, std::abs(s1[j] - s2[j]));}
  EXPECT_LT(d, 1e-8 * m);
}

TEST(Live, WarmStartSkipsSearch)
{
  Grid g = room(true, true);
  auto bodies = conformal_nav::bodies_from_grid(g, A, 0.25);
  auto sys = std::make_shared<conformal_nav::PanelSystem>(bodies);
  PanelPlanner pl;
  auto cold = pl.plan(bodies, A, B, &g);
  ASSERT_TRUE(cold.front().ok);
  conformal_nav::PlanOptions o;
  o.system = sys.get();
  o.init = {{cold.front().gammas, cold.front().theta}};
  o.refine = false;
  auto warm = pl.plan(bodies, A + 0.2, B, &g, o);
  ASSERT_TRUE(warm.front().ok);
  EXPECT_EQ(warm.size(), 1u);                       // no enumeration, no refinement
}

// ------------------------------------------------------------------ hybrid homotopy
TEST(Hybrid, SignsMatchSide)
{
  std::vector<Body> bodies{conformal_nav::circle_body(cd(5.0, 0.0), 0.8)};
  LineFrameField f(bodies, cd(1.0, 0.0), cd(9.0, 0.0));
  std::vector<int> rel;
  std::vector<cd> above{cd(1, 0), cd(5, 1.5), cd(9, 0)}, below{cd(1, 0), cd(5, -1.5), cd(9, 0)};
  EXPECT_EQ(conformal_nav::homotopy_signs(f, above, 1.0, rel)[0], -1.0);
  EXPECT_EQ(conformal_nav::homotopy_signs(f, below, 1.0, rel)[0], 1.0);
  // and the field agrees: Gamma = -1 passes above
  auto tr = f.trace({-1.0});
  ASSERT_TRUE(tr.done);
  EXPECT_GT(y_at(tr.path, 5.0), 0.8);
}

TEST(Hybrid, ManyPillarsNoEnumeration)
{
  // 14 x 6 m room, 16 pillars along the A-B line: 2^16 sign patterns
  Grid g;
  g.res = 0.05;
  g.W = 280;
  g.H = 120;
  g.occ.assign(g.W * g.H, 0);
  std::vector<cd> pillars;
  for (int k = 0; k < 16; ++k) {
    pillars.emplace_back(1.5 + 11.0 * k / 15.0, 3.0 + 0.5 * std::sin(1.7 * k));
  }
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {
      cd c = g.res * cd(j + 0.5, i + 0.5);
      bool wall = i < 2 || j < 2 || i >= g.H - 2 || j >= g.W - 2;
      bool pil = false;
      for (const cd & p : pillars) {pil = pil || std::abs(c - p) < 0.2;}
      g.occ[i * g.W + j] = wall || pil;
    }
  }
  conformal_nav::PlannerParams pp;
  PanelPlanner hybrid(pp);
  auto t0 = std::chrono::steady_clock::now();
  auto c = hybrid.plan(g, cd(0.6, 3.0), cd(13.4, 3.0));
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  ASSERT_FALSE(c.empty());
  EXPECT_TRUE(c.front().ok);
  EXPECT_LT(c.front().length, 1.2 * 12.8);
  std::printf("hybrid, 16 pillars: %.3f s, %zu candidates\n", dt, c.size());
  EXPECT_LT(c.size(), 200u);           // no 2^k enumeration
}
