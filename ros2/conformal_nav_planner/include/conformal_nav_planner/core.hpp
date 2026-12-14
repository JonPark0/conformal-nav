// Line-frame panel planner (C++ port of conformal_nav/panel.py). No ROS deps.
//
// Frames:  Global z  >  Complex zeta = (z - A) / (B - A)  >  Local t (per panel)
// Field:   Psi = arg(zeta / (1 - zeta)) + sum_j gamma_j psi_j(zeta)
// Path:    the level set Psi = Psi(A+) from A to B (pre-image of the straight
//          line A-B in the w-plane), traced by predictor-corrector continuation.
#pragma once

#include <complex>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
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

// Boundary system of a set of bodies in the GLOBAL frame. It does not depend on
// A or B (in the line frame strengths scale by |AB| and Psi shifts by a constant
// that the per-body constants absorb), so it is factorised once per map.
// Ordering of unknowns / equations: [gamma (P), c (N)] / [boundary (P), circulation (N)].
class SystemSolver
{
public:
  virtual ~SystemSolver() = default;
  virtual Eigen::MatrixXd solve(const Eigen::MatrixXd & rhs) const = 0;
};

class PanelSystem : public SystemSolver
{
public:
  explicit PanelSystem(const std::vector<Body> & bodies);
  Eigen::MatrixXd solve(const Eigen::MatrixXd & rhs) const override;
  int P = 0, N = 0;
  std::vector<cd> mid, h;
  std::vector<Body> bodies;

private:
  Eigen::PartialPivLU<Eigen::MatrixXd> lu_;
};

// Static system + extra (moving) bodies by block elimination (Schur complement):
// O(P_s^2 P_d) per update instead of O((P_s + P_d)^3).
// Unknown order: [gamma_s, gamma_d, c_s, c_d] (bodies = static + dynamic).
class DynamicSystem : public SystemSolver
{
public:
  DynamicSystem(std::shared_ptr<const PanelSystem> stat, const std::vector<Body> & dynamic);
  Eigen::MatrixXd solve(const Eigen::MatrixXd & rhs) const override;

private:
  std::shared_ptr<const PanelSystem> s_;
  int Ps_, Ns_, Pd_, Nd_;
  Eigen::MatrixXd R_, SC_;
  Eigen::PartialPivLU<Eigen::MatrixXd> lu_;
};

class LineFrameField
{
public:
  // system: factorisation of the same bodies (global frame) to reuse, or null
  LineFrameField(
    const std::vector<Body> & bodies, cd A, cd B, const SystemSolver * system = nullptr);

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
  void solve(const SystemSolver * system);

  cd A_, B_;
  std::vector<Body> bodies_;
  std::vector<cd> mid_, h_;
  std::vector<double> ah_, L_, c_ah_;
  std::vector<int> owner_, hole_idx_;
  int P_ = 0, N_ = 0;
  std::vector<double> g0_, scale_;
  std::vector<std::vector<double>> gk_;
};

// ------------------------------------------------------------------ speed
// Speed profile of a fixed path (conformal_nav/speed.py): v <= v_max,
// v <= sqrt(2 a_brake (d - margin)) (clearance d), v <= sqrt(a_lat / kappa),
// forward (a_acc) / backward (a_brake) passes, v = 0 at both ends.
struct SpeedLimits
{
  double v_max = 1.0, a_acc = 0.5, a_brake = 0.8, a_lat = 0.6, margin = 0.05, v_min = 0.05;
};

struct SpeedProfile
{
  std::vector<double> s, v, t, v_clear, v_curv, d, kappa;
  std::vector<cd> points;
  double time() const {return t.empty() ? 0.0 : t.back();}
  // 0 free, 1 clearance-limited, 2 bend-limited
  std::vector<int> binding(const SpeedLimits & lim) const;
};

std::vector<double> curvature(const std::vector<cd> & p, double ds, double smooth = 0.1);
SpeedProfile speed_profile(
  const std::vector<cd> & path, const std::function<double(cd)> & clearance,
  const SpeedLimits & lim, double ds = 0.05, double smooth = 0.1);
double polygon_clearance(const std::vector<Body> & bodies, cd z);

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
  double time = std::numeric_limits<double>::infinity();   // travel time (speed mode)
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
  bool hybrid = true;         // homotopy class from a coarse grid A* (needs a grid);
                              // false: enumerate 2^k circulation signs
  bool speed = false;         // cost = travel time under `limits`, and raise the
                              // circulation of holes that slow the path down
  SpeedLimits limits;
};

// Live replanning hooks (see conformal_nav/live.py)
struct PlanOptions
{
  const SystemSolver * system = nullptr;                    // reuse a factorisation
  std::vector<std::pair<std::vector<double>, double>> init; // warm start (gammas, theta)
  std::vector<int> rel;                                     // holes with a circulation
  bool use_rel = false;                                     // use `rel` instead of the default
  bool refine = true;
};

class PanelPlanner
{
public:
  explicit PanelPlanner(PlannerParams p = PlannerParams()) : p_(p) {}

  // Plan on polygons; `grid` (optional) adds an exact occupancy check.
  std::vector<Candidate> plan(
    const std::vector<Body> & bodies, cd A, cd B, const Grid * grid = nullptr,
    const PlanOptions & opt = PlanOptions()) const;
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
  void speed_boost(
    const LineFrameField & f, std::vector<Candidate> & cands, const Grid * grid) const;

  PlannerParams p_;
};

std::vector<cd> densify(const std::vector<cd> & p, double ds);

// 8-connected A* on the grid (cell centres, A and B as end points); empty if none.
std::vector<cd> grid_astar(const Grid & g, cd A, cd B);

// Circulation signs that put the streamline in the homotopy class of `path`
// (see conformal_nav.panel.homotopy_signs). `rel` gets the holes with a sign.
std::vector<double> homotopy_signs(
  const LineFrameField & f, const std::vector<cd> & path, double near, std::vector<int> & rel);

// ------------------------------------------------------------------ focus
// Max displacement (m) of the path per unit change of each hole's normalised
// circulation (conformal_nav/focus.py: steering).
std::vector<double> steering(
  const LineFrameField & f, const Candidate & c, double delta = 0.15, int n = 200);

// Importance (0..1) of the obstacle surface cells of `map` (not inflated) for
// the path of `prof`: proximity (clearance limits the speed) and, optionally,
// steering of the holes that shape the path (conformal_nav/focus.py).
struct FocusParams
{
  double sigma = 0.3, radius = 1.5, w_steer = 0.7;
};
std::vector<float> importance(
  const Grid & map, const SpeedProfile & prof, const SpeedLimits & lim,
  const std::vector<Body> * bodies = nullptr, const std::vector<int> * hole_idx = nullptr,
  const std::vector<double> * steer = nullptr, const FocusParams & fp = FocusParams());

}  // namespace conformal_nav
