#include <gtest/gtest.h>

#include <cmath>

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
