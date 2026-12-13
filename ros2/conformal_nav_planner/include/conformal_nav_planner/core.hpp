// Line-frame panel planner (C++ port of conformal_nav/panel.py). No ROS deps.
//
// Frames:  Global z  >  Complex zeta = (z - A) / (B - A)  >  Local t (per panel)
// Field:   Psi = arg(zeta / (1 - zeta)) + sum_j gamma_j psi_j(zeta)
// Path:    the level set Psi = Psi(A+) from A to B (pre-image of the straight
//          line A-B in the w-plane), traced by predictor-corrector continuation.
#pragma once

#include <complex>
#include <cstdint>
#include <random>
#include <vector>

#include <Eigen/Dense>

namespace conformal_nav
{

using cd = std::complex<double>;
using Loop = std::vector<cd>;

// ------------------------------------------------------------------ geometry
struct Body
{
  Loop v;              // closed loop, global coordinates, no repeated end point
  bool outer = false;  // room boundary that encloses the free space
};

double polygon_area(const Loop & loop);
Loop simplify_loop(const Loop & loop, double tol, double max_len);
Body circle_body(cd c, double r, int n = 48);
Body rect_body(double x0, double y0, double x1, double y1, double max_len = 0.2);
bool point_in_polygon(cd p, const Loop & loop);
double seg_dist(cd p, cd a, cd b);

// Occupancy grid: occ[i * W + j], row i along +y, column j along +x.
struct Grid
{
  int W = 0, H = 0;
  double res = 0.05;
  cd origin{0.0, 0.0};          // world position of the corner of cell (0, 0)
  std::vector<uint8_t> occ;     // 1 = obstacle

  bool in_bounds(int i, int j) const {return i >= 0 && j >= 0 && i < H && j < W;}
  bool occupied(int i, int j) const {return !in_bounds(i, j) || occ[i * W + j];}
  void to_cell(cd z, int & i, int & j) const;
  Grid crop(int i0, int j0, int i1, int j1) const;    // [i0, i1) x [j0, j1)
};

// 4-connected free component that contains `seed` (one byte per cell).
std::vector<uint8_t> free_component(const Grid & g, int si, int sj);
// Boundary loops of that component: [outer, hole, hole, ...].
std::vector<Body> bodies_from_grid(const Grid & g, cd seed, double max_len, double tol = -1.0);

// ------------------------------------------------------------------ tightening
// Signed distance (m) to the obstacle boundary of a grid (> 0 in free space),
// bilinear on cell centres. The grid edge counts as a wall.
class SDF
{
public:
  explicit SDF(const Grid & g);
  double res() const {return res_;}
  // value and gradient (as a complex) of the SDF, or of `field` (same layout)
  double eval(cd z, cd * grad = nullptr, const std::vector<double> * field = nullptr) const;
  // attainable clearance: min(c, frac * T - res / 2), T = local thickness
  const std::vector<double> & cap(double c, double frac = 0.8);

private:
  int W_, H_;
  double res_;
  cd origin_;
  std::vector<double> s_;
  double cap_c_ = -1.0;
  std::vector<double> cap_;
};

std::vector<cd> resample(const std::vector<cd> & p, double ds);
double path_length(const std::vector<cd> & p);
// Shortest path in the homotopy class of `path` with clearance >= c
// (conformal_nav/shorten.py). Returns `path` unchanged if the check fails.
std::vector<cd> shorten(const std::vector<cd> & path, SDF & sdf, double clearance);

// ------------------------------------------------------------------ the field
struct TraceParams
{
  double h_max = 0.03, h_min = 0.002, max_len = 8.0, eps = 1e-3;
};

struct TraceResult
{
  std::vector<cd> path;   // global coordinates, continuation points
  bool done = false;
};

class LineFrameField
{
public:
  LineFrameField(const std::vector<Body> & bodies, cd A, cd B);

  cd to_local(cd z) const {return (z - A_) / (B_ - A_);}
  cd to_global(cd zeta) const {return A_ + (B_ - A_) * zeta;}

  int num_panels() const {return P_;}
  const std::vector<int> & hole_idx() const {return hole_idx_;}
  const std::vector<Body> & bodies() const {return bodies_;}

  // panel strengths for normalised circulations (one per hole)
  std::vector<double> strengths(const std::vector<double> & gammas) const;
  void psi_dw(cd zeta, const std::vector<double> & S, double * psi, cd * dw) const;
  double psi(cd zeta, const std::vector<double> & S) const;
  TraceResult trace(
    const std::vector<double> & gammas, double theta = 0.0,
    const TraceParams & tp = TraceParams()) const;

  static double psi_ss(cd zeta) {return std::arg(zeta / (1.0 - zeta));}
  static cd dw_ss(cd zeta) {return 1.0 / zeta + 1.0 / (1.0 - zeta);}

private:
  void unit(cd zeta, int j, double * psi, cd * dw) const;
  void solve();

  cd A_, B_;
  std::vector<Body> bodies_;
  std::vector<cd> mid_, h_;
  std::vector<double> ah_, L_, c_ah_;
  std::vector<int> owner_, hole_idx_;
  int P_ = 0, N_ = 0;
  std::vector<double> g0_, scale_;
  std::vector<std::vector<double>> gk_;
};

// ------------------------------------------------------------------ planner
struct Candidate
{
  std::vector<double> gammas;
  double theta = 0.0;
  std::vector<cd> path;   // densified, global
  std::vector<cd> raw;    // continuation points, global
  std::vector<cd> stream; // streamline before tightening (empty if not tightened)
  bool ok = false;
  double length = 0.0, clearance = 0.0, cost = 0.0;
};

struct PlannerParams
{
  double max_len = 0.25;      // panel length (m)
  double w_curv = 0.2;        // curvature weight in the cost
  double min_clear = 0.0;     // reject paths closer than this to a panel (m)
  double corridor = 0.25;     // relevance band around A-B (line-frame units)
  bool tune_exit = true;      // vary the exit angle at A
  int top = 2;                // refinement seeds
  bool refine = true;
  unsigned seed = 0;
  double shorten = 0.0;       // > 0: tighten the best path with this clearance (m)
};

class PanelPlanner
{
public:
  explicit PanelPlanner(PlannerParams p = PlannerParams()) : p_(p) {}

  // Plan on polygons; `grid` (optional) adds an exact occupancy check.
  std::vector<Candidate> plan(
    const std::vector<Body> & bodies, cd A, cd B, const Grid * grid = nullptr) const;
  // Plan on a grid: boundary loops of A's free component, then plan().
  std::vector<Candidate> plan(const Grid & grid, cd A, cd B) const;

  const PlannerParams & params() const {return p_;}

private:
  std::vector<Candidate> evaluate(
    const LineFrameField & f, const std::vector<std::vector<double>> & G,
    const std::vector<double> & T, const Grid * grid) const;
  void check(
    const LineFrameField & f, const std::vector<cd> & path, const Grid * grid,
    double & clr, bool & free) const;

  PlannerParams p_;
};

std::vector<cd> densify(const std::vector<cd> & p, double ds);

}  // namespace conformal_nav
