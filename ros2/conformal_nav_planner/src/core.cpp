#include "conformal_nav_planner/core.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <queue>
#include <limits>
#include <set>

namespace conformal_nav
{

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kInf = std::numeric_limits<double>::infinity();
const cd kI{0.0, 1.0};

double wrap(double x) {return std::remainder(x, kTwoPi);}

cd xlogx(cd x) {return std::abs(x) == 0.0 ? cd(0.0) : x * std::log(x);}

// Douglas-Peucker on an open polyline [first, last] (inclusive)
void dp(const Loop & p, size_t a, size_t b, double tol, std::vector<char> & keep)
{
  if (b <= a + 1) {return;}
  cd ab = p[b] - p[a];
  double best = -1.0;
  size_t k = a;
  for (size_t i = a + 1; i < b; ++i) {
    double d = std::abs(ab) < 1e-12 ? std::abs(p[i] - p[a]) :
      std::abs(((p[i] - p[a]) * std::conj(ab)).imag()) / std::abs(ab);
    if (d > best) {best = d; k = i;}
  }
  if (best <= tol) {return;}
  keep[k] = 1;
  dp(p, a, k, tol, keep);
  dp(p, k, b, tol, keep);
}

}  // namespace

// ------------------------------------------------------------------ geometry
double polygon_area(const Loop & l)
{
  double s = 0.0;
  for (size_t i = 0; i < l.size(); ++i) {
    const cd & p = l[i];
    const cd & q = l[(i + 1) % l.size()];
    s += p.real() * q.imag() - q.real() * p.imag();
  }
  return 0.5 * s;
}

Loop simplify_loop(const Loop & loop, double tol, double max_len)
{
  const size_t n = loop.size();
  if (n < 3) {return loop;}
  size_t k = 0;
  for (size_t i = 1; i < n; ++i) {
    if (std::abs(loop[i] - loop[0]) > std::abs(loop[k] - loop[0])) {k = i;}
  }
  // closed loop as an open polyline 0..k..n (index n == 0)
  Loop open(loop.begin(), loop.end());
  open.push_back(loop[0]);
  std::vector<char> keep(n + 1, 0);
  keep[0] = keep[k] = keep[n] = 1;
  dp(open, 0, k, tol, keep);
  dp(open, k, n, tol, keep);
  Loop simp;
  for (size_t i = 0; i < n; ++i) {
    if (keep[i]) {simp.push_back(open[i]);}
  }
  Loop out;
  for (size_t i = 0; i < simp.size(); ++i) {
    cd p = simp[i], q = simp[(i + 1) % simp.size()];
    int m = std::max(1, static_cast<int>(std::ceil(std::abs(q - p) / max_len)));
    for (int s = 0; s < m; ++s) {out.push_back(p + (q - p) * (static_cast<double>(s) / m));}
  }
  return out;
}

Body circle_body(cd c, double r, int n)
{
  Body b;
  for (int i = 0; i < n; ++i) {b.v.push_back(c + r * std::exp(kI * (kTwoPi * i / n)));}
  return b;
}

Body rect_body(double x0, double y0, double x1, double y1, double max_len)
{
  Loop l{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  return Body{simplify_loop(l, 1e-9, max_len), false};
}

bool point_in_polygon(cd p, const Loop & l)
{
  bool in = false;
  for (size_t i = 0, j = l.size() - 1; i < l.size(); j = i++) {
    const cd & a = l[i];
    const cd & b = l[j];
    if ((a.imag() > p.imag()) != (b.imag() > p.imag())) {
      double x = a.real() + (p.imag() - a.imag()) * (b.real() - a.real()) / (b.imag() - a.imag());
      if (p.real() < x) {in = !in;}
    }
  }
  return in;
}

double seg_dist(cd p, cd a, cd b)
{
  cd ab = b - a;
  double t = ((p - a) * std::conj(ab)).real() / std::max(std::norm(ab), 1e-18);
  t = std::clamp(t, 0.0, 1.0);
  return std::abs(p - (a + t * ab));
}

void Grid::to_cell(cd z, int & i, int & j) const
{
  cd q = (z - origin) / res;
  i = static_cast<int>(std::floor(q.imag()));
  j = static_cast<int>(std::floor(q.real()));
}

Grid Grid::crop(int i0, int j0, int i1, int j1) const
{
  i0 = std::max(i0, 0); j0 = std::max(j0, 0);
  i1 = std::min(i1, H); j1 = std::min(j1, W);
  Grid g;
  g.H = std::max(0, i1 - i0);
  g.W = std::max(0, j1 - j0);
  g.res = res;
  g.origin = origin + res * cd(j0, i0);
  g.occ.resize(static_cast<size_t>(g.W) * g.H);
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {g.occ[i * g.W + j] = occ[(i + i0) * W + (j + j0)];}
  }
  return g;
}

std::vector<uint8_t> free_component(const Grid & g, int si, int sj)
{
  std::vector<uint8_t> comp(static_cast<size_t>(g.W) * g.H, 0);
  if (g.occupied(si, sj)) {return comp;}
  std::deque<std::pair<int, int>> q{{si, sj}};
  comp[si * g.W + sj] = 1;
  const int di[4] = {1, -1, 0, 0}, dj[4] = {0, 0, 1, -1};
  while (!q.empty()) {
    auto [i, j] = q.front();
    q.pop_front();
    for (int k = 0; k < 4; ++k) {
      int a = i + di[k], b = j + dj[k];
      if (!g.occupied(a, b) && !comp[a * g.W + b]) {
        comp[a * g.W + b] = 1;
        q.emplace_back(a, b);
      }
    }
  }
  return comp;
}

std::vector<Body> bodies_from_grid(const Grid & g, cd seed, double max_len, double tol)
{
  if (tol < 0) {tol = 0.5 * g.res;}
  int si, sj;
  g.to_cell(seed, si, sj);
  auto comp = free_component(g, si, sj);
  auto in = [&](int i, int j) {return g.in_bounds(i, j) && comp[i * g.W + j];};
  // boundary edges on the cell-corner lattice, oriented with the component on
  // the left; corner (x, y) = corner of cell (i = y, j = x)
  const int CW = g.W + 1, CH = g.H + 1;
  std::vector<uint8_t> out(static_cast<size_t>(CW) * CH, 0);   // bit d: edge in dir d
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {
      if (!comp[i * g.W + j]) {continue;}
      if (!in(i - 1, j)) {out[i * CW + j] |= 1;}               // +x along the bottom
      if (!in(i, j + 1)) {out[i * CW + j + 1] |= 2;}           // +y along the right
      if (!in(i + 1, j)) {out[(i + 1) * CW + j + 1] |= 4;}     // -x along the top
      if (!in(i, j - 1)) {out[(i + 1) * CW + j] |= 8;}         // -y along the left
    }
  }
  const int dx[4] = {1, 0, -1, 0}, dy[4] = {0, 1, 0, -1};
  std::vector<Loop> loops;
  for (int c0 = 0; c0 < CW * CH; ++c0) {
    while (out[c0]) {
      int d = 0;
      while (!(out[c0] >> d & 1)) {++d;}
      int c = c0;
      Loop mids;
      while (true) {
        out[c] &= ~(1 << d);
        int x = c % CW, y = c / CW;
        mids.push_back(g.origin + g.res * cd(x + 0.5 * dx[d], y + 0.5 * dy[d]));
        c = (y + dy[d]) * CW + (x + dx[d]);
        if (!out[c]) {break;}
        // prefer the left turn (keeps 4-connected regions apart), then straight
        const int pref[3] = {(d + 1) % 4, d, (d + 3) % 4};
        int nd = -1;
        for (int p : pref) {
          if (out[c] >> p & 1) {nd = p; break;}
        }
        if (nd < 0) {break;}
        d = nd;
      }
      if (mids.size() >= 3) {loops.push_back(simplify_loop(mids, tol, max_len));}
    }
  }
  std::vector<Body> bodies;
  if (loops.empty()) {return bodies;}
  size_t k = 0;
  for (size_t i = 1; i < loops.size(); ++i) {
    if (std::abs(polygon_area(loops[i])) > std::abs(polygon_area(loops[k]))) {k = i;}
  }
  bodies.push_back(Body{loops[k], true});
  for (size_t i = 0; i < loops.size(); ++i) {
    if (i != k) {bodies.push_back(Body{loops[i], false});}
  }
  return bodies;
}

// ------------------------------------------------------------------ the field
namespace
{
// unit-strength panel (mid, h) at z: stream function and dw/dz
void unit_influence(cd z, cd mid, cd h, double ah, double c_ah, double * psi, cd * dw)
{
  cd t = (z - mid) / h;
  double a2 = std::norm(t);
  double I;
  cd D;
  if (a2 <= 9.0) {                       // exact closed form
    I = (xlogx(t + 1.0) - xlogx(t - 1.0)).real() - 2.0;
    if (dw) {D = std::log(t + 1.0) - std::log(t - 1.0);}
  } else {                               // multipole series (far field)
    cd u = 1.0 / t, u2 = u * u;
    I = std::log(a2) - (u2 / 3.0 + u2 * u2 / 10.0).real();
    if (dw) {D = 2.0 * u * (1.0 + u2 / 3.0 + u2 * u2 / 5.0);}
  }
  if (psi) {*psi = -ah / kTwoPi * (c_ah + I);}
  if (dw) {*dw = -kI * ah / (kTwoPi * h) * D;}
}

void geometry(
  const std::vector<Body> & bodies, std::vector<cd> & mid, std::vector<cd> & h,
  std::vector<int> & owner)
{
  for (size_t k = 0; k < bodies.size(); ++k) {
    const Loop & v = bodies[k].v;
    for (size_t i = 0; i < v.size(); ++i) {
      cd p = v[i], q = v[(i + 1) % v.size()];
      mid.push_back(0.5 * (p + q));
      h.push_back(0.5 * (q - p));
      owner.push_back(static_cast<int>(k));
    }
  }
}

// psi of panels (cm, ch) at points rm: (rm.size() x cm.size())
Eigen::MatrixXd influence(const std::vector<cd> & rm, const std::vector<cd> & cm, const std::vector<cd> & ch)
{
  Eigen::MatrixXd M(rm.size(), cm.size());
  std::vector<double> ah(ch.size()), c_ah(ch.size());
  for (size_t j = 0; j < ch.size(); ++j) {ah[j] = std::abs(ch[j]); c_ah[j] = 2.0 * std::log(ah[j]);}
  #pragma omp parallel for schedule(static)
  for (long r = 0; r < static_cast<long>(rm.size()); ++r) {
    for (size_t c = 0; c < cm.size(); ++c) {
      unit_influence(rm[r], cm[c], ch[c], ah[c], c_ah[c], &M(r, c), nullptr);
    }
  }
  return M;
}

Eigen::MatrixXd assemble(const std::vector<cd> & mid, const std::vector<cd> & h,
  const std::vector<int> & owner, int N)
{
  const int P = static_cast<int>(mid.size());
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(P + N, P + N);
  K.topLeftCorner(P, P) = influence(mid, mid, h);
  for (int r = 0; r < P; ++r) {
    K(r, P + owner[r]) = -1.0;
    K(P + owner[r], r) = 2.0 * std::abs(h[r]);
  }
  return K;
}
}  // namespace

PanelSystem::PanelSystem(const std::vector<Body> & b)
: bodies(b)
{
  std::vector<int> owner;
  geometry(bodies, mid, h, owner);
  P = static_cast<int>(mid.size());
  N = static_cast<int>(bodies.size());
  lu_ = assemble(mid, h, owner, N).partialPivLu();
}

Eigen::MatrixXd PanelSystem::solve(const Eigen::MatrixXd & rhs) const {return lu_.solve(rhs);}

DynamicSystem::DynamicSystem(std::shared_ptr<const PanelSystem> stat, const std::vector<Body> & dyn)
: s_(std::move(stat))
{
  std::vector<cd> md, hd;
  std::vector<int> od;
  geometry(dyn, md, hd, od);
  Ps_ = s_->P; Ns_ = s_->N;
  Pd_ = static_cast<int>(md.size()); Nd_ = static_cast<int>(dyn.size());
  Eigen::MatrixXd C = Eigen::MatrixXd::Zero(Ps_ + Ns_, Pd_ + Nd_);
  C.topLeftCorner(Ps_, Pd_) = influence(s_->mid, md, hd);
  R_ = Eigen::MatrixXd::Zero(Pd_ + Nd_, Ps_ + Ns_);
  R_.topLeftCorner(Pd_, Ps_) = influence(md, s_->mid, s_->h);
  SC_ = s_->solve(C);
  lu_ = (assemble(md, hd, od, Nd_) - R_ * SC_).partialPivLu();
}

Eigen::MatrixXd DynamicSystem::solve(const Eigen::MatrixXd & b) const
{
  const int m = static_cast<int>(b.cols());
  Eigen::MatrixXd bs(Ps_ + Ns_, m), bd(Pd_ + Nd_, m);
  bs << b.topRows(Ps_), b.middleRows(Ps_ + Pd_, Ns_);
  bd << b.middleRows(Ps_, Pd_), b.bottomRows(Nd_);
  Eigen::MatrixXd ys = s_->solve(bs);
  Eigen::MatrixXd ud = lu_.solve(bd - R_ * ys);
  Eigen::MatrixXd us = ys - SC_ * ud;
  Eigen::MatrixXd x(b.rows(), m);
  x << us.topRows(Ps_), ud.topRows(Pd_), us.bottomRows(Ns_), ud.bottomRows(Nd_);
  return x;
}

LineFrameField::LineFrameField(
  const std::vector<Body> & bodies, cd A, cd B, const SystemSolver * system)
: A_(A), B_(B), bodies_(bodies)
{
  N_ = static_cast<int>(bodies.size());
  for (int k = 0; k < N_; ++k) {
    const Loop & v = bodies[k].v;
    for (size_t i = 0; i < v.size(); ++i) {
      cd p = to_local(v[i]), q = to_local(v[(i + 1) % v.size()]);
      mid_.push_back(0.5 * (p + q));
      h_.push_back(0.5 * (q - p));                       // Complex > Local
      owner_.push_back(k);
    }
    if (!bodies[k].outer) {hole_idx_.push_back(k);}
  }
  P_ = static_cast<int>(mid_.size());
  for (int j = 0; j < P_; ++j) {
    ah_.push_back(std::abs(h_[j]));
    L_.push_back(2.0 * ah_[j]);
    c_ah_.push_back(2.0 * std::log(ah_[j]));
  }
  solve(system);
}

void LineFrameField::unit(cd zeta, int j, double * psi, cd * dw) const
{
  unit_influence(zeta, mid_[j], h_[j], ah_[j], c_ah_[j], psi, dw);
}

void LineFrameField::solve(const SystemSolver * system)
{
  const int n = P_ + N_;
  const int nh = static_cast<int>(hole_idx_.size());
  // Psi_ss at midpoints, unwrapped along each loop (branch cut of the pair)
  std::vector<double> ss(P_);
  for (int r = 0; r < P_; ++r) {ss[r] = psi_ss(mid_[r]);}
  for (int r = 1; r < P_; ++r) {
    if (owner_[r] == owner_[r - 1]) {ss[r] = ss[r - 1] + wrap(ss[r] - ss[r - 1]);}
  }
  Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(n, 1 + nh);
  for (int r = 0; r < P_; ++r) {rhs(r, 0) = -ss[r];}
  for (int m = 0; m < nh; ++m) {rhs(P_ + hole_idx_[m], 1 + m) = 1.0;}
  Eigen::MatrixXd X = system ? Eigen::MatrixXd(system->solve(rhs) * std::abs(B_ - A_)) :
    Eigen::MatrixXd(assemble(mid_, h_, owner_, N_).partialPivLu().solve(rhs));
  g0_.assign(X.col(0).data(), X.col(0).data() + P_);
  gk_.assign(nh, std::vector<double>(P_));
  scale_.assign(nh, 0.0);
  for (int m = 0; m < nh; ++m) {
    for (int c = 0; c < P_; ++c) {gk_[m][c] = X(c, 1 + m);}
    Loop v;
    cd mean = 0.0;
    for (const cd & z : bodies_[hole_idx_[m]].v) {v.push_back(to_local(z)); mean += v.back();}
    mean /= static_cast<double>(v.size());
    double r_eff = std::sqrt(std::abs(polygon_area(v)) / kPi);
    scale_[m] = 4.0 * kPi * r_eff * std::abs(dw_ss(mean));
  }
}

std::vector<double> LineFrameField::strengths(const std::vector<double> & g) const
{
  std::vector<double> S = g0_;
  for (size_t m = 0; m < gk_.size() && m < g.size(); ++m) {
    if (g[m] == 0.0) {continue;}
    double s = g[m] * scale_[m];
    for (int c = 0; c < P_; ++c) {S[c] += s * gk_[m][c];}
  }
  return S;
}

void LineFrameField::psi_dw(cd z, const std::vector<double> & S, double * psi, cd * dw) const
{
  double p = psi_ss(z);
  cd d = dw_ss(z);
  for (int j = 0; j < P_; ++j) {
    double pj;
    cd dj;
    unit(z, j, psi ? &pj : nullptr, dw ? &dj : nullptr);
    if (psi) {p += S[j] * pj;}
    if (dw) {d += S[j] * dj;}
  }
  if (psi) {*psi = p;}
  if (dw) {*dw = d;}
}

double LineFrameField::psi(cd z, const std::vector<double> & S) const
{
  double p;
  psi_dw(z, S, &p, nullptr);
  return p;
}

TraceResult LineFrameField::trace(
  const std::vector<double> & gammas, double theta, const TraceParams & tp) const
{
  const std::vector<double> S = strengths(gammas);
  TraceResult res;
  cd z = tp.eps * std::exp(kI * theta);
  double psi0;
  cd dprev;
  psi_dw(z, S, &psi0, &dprev);
  std::vector<cd> loc{0.0, z};
  double length = tp.eps;
  double hmin_panel = kInf;
  for (double a : ah_) {hmin_panel = std::min(hmin_panel, 0.5 * a);}
  const double h_lo = std::max(tp.h_min, P_ ? hmin_panel : tp.h_min);
  const int iters = static_cast<int>(tp.max_len / tp.h_min);
  for (int it = 0; it < iters; ++it) {
    double dpan = kInf;
    for (const cd & m : mid_) {dpan = std::min(dpan, std::abs(z - m));}
    double h = std::clamp(0.7 * std::min(dpan, std::abs(z - 1.0)), h_lo, std::max(h_lo, tp.h_max));
    cd v = std::conj(dprev);
    double sp = std::abs(v);
    bool stalled = sp < 1e-9;
    cd zp = z + h * v / (stalled ? 1.0 : sp);
    cd d;
    for (int k = 0; k < 2; ++k) {                        // Newton onto the level set
      double ps;
      psi_dw(zp, S, &ps, &d);
      double r = wrap(ps - psi0);
      cd g(d.imag(), d.real());                          // grad Psi as a complex
      zp -= r * g / std::max(std::norm(g), 1e-18);
    }
    dprev = d;
    length += std::abs(zp - z);
    z = zp;
    if (std::abs(zp - 1.0) < std::max(h, 1e-3) * 1.01) {
      loc.push_back(1.0);
      res.done = true;
      break;
    }
    loc.push_back(z);
    if (stalled || length > tp.max_len || !std::isfinite(z.real()) || !std::isfinite(z.imag())) {
      break;
    }
  }
  res.path.reserve(loc.size());
  for (const cd & q : loc) {res.path.push_back(to_global(q));}
  return res;
}

// ------------------------------------------------------------------ planner
std::vector<cd> densify(const std::vector<cd> & p0, double ds)
{
  std::vector<cd> p;
  for (const cd & q : p0) {
    if (p.empty() || std::abs(q - p.back()) > 1e-12) {p.push_back(q);}
  }
  const int n = static_cast<int>(p.size());
  if (n < 4) {return p;}
  std::vector<double> s(n, 0.0);
  for (int i = 1; i < n; ++i) {s[i] = s[i - 1] + std::abs(p[i] - p[i - 1]);}
  // natural cubic spline of complex values over arclength (Thomas algorithm)
  std::vector<cd> M(n, 0.0), c(n, 0.0), dd(n, 0.0);
  std::vector<double> diag(n, 1.0), up(n, 0.0);
  for (int i = 1; i < n - 1; ++i) {
    double h0 = s[i] - s[i - 1], h1 = s[i + 1] - s[i];
    double a = h0 / 6.0, b = (h0 + h1) / 3.0, cc = h1 / 6.0;
    cd r = (p[i + 1] - p[i]) / h1 - (p[i] - p[i - 1]) / h0;
    double w = b - a * up[i - 1];
    up[i] = cc / w;
    dd[i] = (r - a * dd[i - 1]) / w;
  }
  for (int i = n - 2; i >= 1; --i) {M[i] = dd[i] - up[i] * M[i + 1];}
  const int m = std::max(static_cast<int>(s[n - 1] / ds), 2);
  std::vector<cd> out;
  out.reserve(m + 1);
  int k = 0;
  for (int q = 0; q <= m; ++q) {
    double t = s[n - 1] * q / m;
    while (k < n - 2 && t > s[k + 1]) {++k;}
    double h = s[k + 1] - s[k];
    double A = (s[k + 1] - t) / h, B = (t - s[k]) / h;
    out.push_back(A * p[k] + B * p[k + 1] +
      ((A * A * A - A) * M[k] + (B * B * B - B) * M[k + 1]) * (h * h / 6.0));
  }
  return out;
}

void PanelPlanner::check(
  const LineFrameField & f, const std::vector<cd> & path, const Grid * grid,
  double & clr, bool & free) const
{
  std::vector<cd> fine;
  const double step = 0.5 * p_.max_len;
  for (size_t i = 0; i + 1 < path.size(); ++i) {
    int n = std::max(1, static_cast<int>(std::ceil(std::abs(path[i + 1] - path[i]) / step)));
    for (int k = 0; k < n; ++k) {fine.push_back(path[i] + (path[i + 1] - path[i]) * (double(k) / n));}
  }
  fine.push_back(path.back());
  clr = kInf;
  free = true;
  for (const Body & b : f.bodies()) {
    for (const cd & z : fine) {
      for (size_t i = 0; i < b.v.size(); ++i) {
        clr = std::min(clr, seg_dist(z, b.v[i], b.v[(i + 1) % b.v.size()]));
      }
      bool ins = point_in_polygon(z, b.v);
      if (b.outer != ins) {free = false;}
    }
  }
  if (grid) {
    for (const cd & z : fine) {
      int i, j;
      grid->to_cell(z, i, j);
      if (grid->occupied(i, j)) {free = false; break;}
    }
  }
}

std::vector<Candidate> PanelPlanner::evaluate(
  const LineFrameField & f, const std::vector<std::vector<double>> & G,
  const std::vector<double> & T, const Grid * grid) const
{
  std::vector<Candidate> out(G.size());
  // candidates are independent: one streamline trace each
  #pragma omp parallel for schedule(dynamic)
  for (long ci = 0; ci < static_cast<long>(G.size()); ++ci) {
    const size_t c = static_cast<size_t>(ci);
    Candidate & k = out[c];
    k.gammas = G[c];
    k.theta = T[c];
    TraceResult tr = f.trace(G[c], T[c]);
    k.raw = tr.path;
    k.path = tr.done ? densify(tr.path, 0.25 * p_.max_len) : tr.path;
    bool free = false;
    if (tr.done) {check(f, k.path, grid, k.clearance, free);}
    k.ok = tr.done && free && k.clearance >= p_.min_clear;
    double L = 0.0, curv = 0.0;
    std::vector<cd> d;
    for (size_t i = 0; i + 1 < k.path.size(); ++i) {
      cd s = k.path[i + 1] - k.path[i];
      L += std::abs(s);
      if (std::abs(s) > 1e-12) {d.push_back(s);}
    }
    if (d.size() > 2) {
      for (size_t i = 0; i + 1 < d.size(); ++i) {curv += std::pow(std::arg(d[i + 1] / d[i]), 2);}
    }
    k.length = L;
    k.cost = k.ok ? L + p_.w_curv * curv : kInf;
    if (k.ok && p_.speed) {
      const auto & bodies = f.bodies();
      auto clr = [&bodies](cd z) {return polygon_clearance(bodies, z);};
      k.time = k.cost = speed_profile(k.path, clr, p_.limits).time();
    }
  }
  return out;
}

std::vector<cd> grid_astar(const Grid & g, cd A, cd B)
{
  int si, sj, ti, tj;
  g.to_cell(A, si, sj);
  g.to_cell(B, ti, tj);
  if (g.occupied(si, sj) || g.occupied(ti, tj)) {return {};}
  const int n = g.W * g.H;
  std::vector<double> gs(n, kInf);
  std::vector<int> parent(n, -1);
  std::vector<uint8_t> closed(n, 0);
  auto h = [&](int i, int j) {
      const double di = std::abs(i - ti), dj = std::abs(j - tj);
      return std::max(di, dj) + (std::sqrt(2.0) - 1.0) * std::min(di, dj);
    };
  using Q = std::pair<double, int>;
  std::priority_queue<Q, std::vector<Q>, std::greater<Q>> open;
  const int s = si * g.W + sj, t = ti * g.W + tj;
  gs[s] = 0.0;
  open.emplace(h(si, sj), s);
  while (!open.empty()) {
    const int u = open.top().second;
    open.pop();
    if (closed[u]) {continue;}
    if (u == t) {break;}
    closed[u] = 1;
    const int ui = u / g.W, uj = u % g.W;
    for (int di = -1; di <= 1; ++di) {
      for (int dj = -1; dj <= 1; ++dj) {
        if (!di && !dj) {continue;}
        const int vi = ui + di, vj = uj + dj;
        if (g.occupied(vi, vj)) {continue;}
        if (di && dj && (g.occupied(ui + di, uj) || g.occupied(ui, uj + dj))) {continue;}
        const int v = vi * g.W + vj;
        const double ng = gs[u] + ((di && dj) ? std::sqrt(2.0) : 1.0);
        if (ng < gs[v]) {
          gs[v] = ng;
          parent[v] = u;
          open.emplace(ng + h(vi, vj), v);
        }
      }
    }
  }
  if (parent[t] < 0 && t != s) {return {};}
  std::vector<cd> out;
  for (int u = t; u >= 0; u = parent[u]) {
    out.push_back(g.origin + g.res * cd(u % g.W + 0.5, u / g.W + 0.5));
  }
  std::reverse(out.begin(), out.end());
  out.front() = A;
  out.back() = B;
  return out;
}

namespace
{
// a point inside polygon v (line frame), as far from the real axis as possible
cd inside_point(const Loop & v)
{
  double x0 = kInf, x1 = -kInf, y0 = kInf, y1 = -kInf;
  cd mean(0.0, 0.0);
  for (const cd & z : v) {
    x0 = std::min(x0, z.real()); x1 = std::max(x1, z.real());
    y0 = std::min(y0, z.imag()); y1 = std::max(y1, z.imag());
    mean += z;
  }
  bool found = false;
  cd best = mean / static_cast<double>(v.size());
  for (int a = 1; a < 8; ++a) {
    for (int b = 1; b < 8; ++b) {
      cd q(x0 + (x1 - x0) * a / 8.0, y0 + (y1 - y0) * b / 8.0);
      if (point_in_polygon(q, v) && (!found || std::abs(q.imag()) > std::abs(best.imag()))) {
        best = q;
        found = true;
      }
    }
  }
  return best;
}
}  // namespace

std::vector<double> homotopy_signs(
  const LineFrameField & f, const std::vector<cd> & path, double near, std::vector<int> & rel)
{
  const auto & holes = f.hole_idx();
  const double L = std::abs(f.to_global(1.0) - f.to_global(0.0));
  Loop loop;
  loop.reserve(path.size() + 2);
  for (const cd & z : path) {loop.push_back(f.to_local(z));}
  loop.emplace_back(1.0, 0.0);
  loop.emplace_back(0.0, 0.0);
  const size_t stride = std::max<size_t>(1, path.size() / 400);
  std::vector<double> g(holes.size(), 0.0);
  rel.clear();
  for (size_t n = 0; n < holes.size(); ++n) {
    Loop v;
    for (const cd & z : f.bodies()[holes[n]].v) {v.push_back(f.to_local(z));}
    const cd p = inside_point(v);
    const bool enclosed = point_in_polygon(p, loop);     // even-odd parity
    double d_line = kInf, d_path = kInf;
    for (const cd & z : v) {
      d_line = std::min(d_line, std::abs(z - cd(std::clamp(z.real(), 0.0, 1.0), 0.0)));
      for (size_t i = 0; i < path.size(); i += stride) {d_path = std::min(d_path, std::abs(z - loop[i]));}
    }
    if (!(enclosed || d_line * L < near || d_path * L < near)) {continue;}
    const bool above = (p.imag() < 0) != enclosed;
    g[n] = above ? -1.0 : 1.0;                            // -1: streamline passes above
    rel.push_back(static_cast<int>(n));
  }
  return g;
}

std::vector<Candidate> PanelPlanner::plan(const Grid & grid, cd A, cd B) const
{
  auto cands = plan(bodies_from_grid(grid, A, p_.max_len), A, B, &grid);
  if (p_.shorten > 0 && !cands.empty() && cands.front().ok) {
    SDF sdf(grid);
    Candidate & c = cands.front();
    auto p = shorten(c.path, sdf, p_.shorten);
    bool keep = p.size() != c.path.size() || p != c.path;
    if (keep && p_.speed) {                // keep the tight path only if faster
      SDF s2(grid);
      auto clr = [&s2](cd z) {return std::max(s2.eval(z), 0.0);};
      const double t = speed_profile(p, clr, p_.limits).time();
      keep = t < speed_profile(c.path, clr, p_.limits).time();
      if (keep) {c.time = c.cost = t;}
    }
    if (keep) {
      c.stream = c.path;
      c.path = p;
      c.length = path_length(p);
    }
  }
  return cands;
}

std::vector<Candidate> PanelPlanner::plan(
  const std::vector<Body> & bodies, cd A, cd B, const Grid * grid, const PlanOptions & opt) const
{
  LineFrameField f(bodies, A, B, opt.system);
  const auto & holes = f.hole_idx();
  const int nh = static_cast<int>(holes.size());
  auto by_cost = [](const Candidate & a, const Candidate & b) {return a.cost < b.cost;};

  // holes near the A-B segment (line frame: AB = [0, 1]), nearest first
  std::vector<std::pair<double, int>> near;
  for (int n = 0; n < nh; ++n) {
    double d = kInf;
    for (const cd & z : bodies[holes[n]].v) {
      cd v = f.to_local(z);
      d = std::min(d, std::abs(v - cd(std::clamp(v.real(), 0.0, 1.0), 0.0)));
    }
    if (d < p_.corridor) {near.emplace_back(d, n);}
  }
  std::sort(near.begin(), near.end());
  const size_t kMaxRel = 10;                       // 2^10 sign patterns at most
  std::set<int> rel;
  for (size_t i = 0; i < near.size() && i < kMaxRel; ++i) {rel.insert(near[i].second);}
  if (opt.use_rel) {rel = std::set<int>(opt.rel.begin(), opt.rel.end());}

  std::vector<Candidate> cands;
  if (!opt.init.empty()) {                         // warm start
    std::vector<std::vector<double>> G;
    std::vector<double> T;
    for (const auto & [g, th] : opt.init) {
      G.push_back(g);
      G.back().resize(nh, 0.0);
      T.push_back(th);
    }
    cands = evaluate(f, G, T, grid);
    std::stable_sort(cands.begin(), cands.end(), by_cost);
  }
  // hybrid: the homotopy class of a coarse grid A* path, one batch of
  // magnitudes x exit angles; enumeration below only if that gives nothing valid
  if (p_.hybrid && grid != nullptr && !(!cands.empty() && cands.front().ok)) {
    const auto coarse = grid_astar(*grid, A, B);
    if (!coarse.empty()) {
      std::vector<int> hrel;
      const auto g = homotopy_signs(f, coarse, 4 * p_.max_len, hrel);
      double th0 = 0.0;
      if (p_.tune_exit) {
        size_t j = 0;
        while (j + 1 < coarse.size() && std::abs(coarse[j] - coarse[0]) < 0.5) {++j;}
        th0 = std::clamp(std::arg(f.to_local(coarse[j]) - f.to_local(coarse[0])), -1.2, 1.2);
      }
      std::vector<double> ths{0.0};
      if (std::abs(th0) > 0.05) {ths.push_back(th0);}
      std::vector<std::vector<double>> G;
      std::vector<double> T;
      for (double fac : {0.4, 1.0, 2.2}) {
        for (double th : ths) {
          std::vector<double> gg = g;
          for (double & x : gg) {x *= fac;}
          G.push_back(gg);
          T.push_back(th);
        }
      }
      // neighbouring classes: flip one sign at a time (O(k) traces, not 2^k)
      for (int n : hrel) {
        for (double fac : {0.6, 1.6}) {
          std::vector<double> gg = g;
          for (double & x : gg) {x *= fac;}
          gg[n] = -gg[n];
          G.push_back(gg);
          T.push_back(0.0);
        }
      }
      auto ev = evaluate(f, G, T, grid);
      cands.insert(cands.end(), ev.begin(), ev.end());
      std::stable_sort(cands.begin(), cands.end(), by_cost);
      if (cands.front().ok) {rel = std::set<int>(hrel.begin(), hrel.end());}
    }
  }
  for (int round = 0; round < ((!cands.empty() && cands.front().ok) ? 0 : 3); ++round) {
    std::vector<int> r(rel.begin(), rel.end());
    std::vector<std::vector<double>> G;
    for (size_t mask = 0; mask < (size_t(1) << r.size()); ++mask) {
      std::vector<double> g(nh, 0.0);
      for (size_t b = 0; b < r.size(); ++b) {g[r[b]] = (mask >> b & 1) ? -1.0 : 1.0;}
      G.push_back(g);
    }
    auto ev = evaluate(f, G, std::vector<double>(G.size(), 0.0), grid);
    cands.insert(cands.end(), ev.begin(), ev.end());
    std::stable_sort(cands.begin(), cands.end(), by_cost);
    if (cands.front().ok || rel.size() >= kMaxRel) {break;}
    // adaptive relevance: holes the failed paths actually ran into
    std::set<int> more;
    for (int n = 0; n < nh; ++n) {
      if (rel.count(n)) {continue;}
      const Loop & v = bodies[holes[n]].v;
      for (size_t c = 0; c < cands.size() && c < 4 && !more.count(n); ++c) {
        for (const cd & z : cands[c].raw) {
          double d = kInf;
          for (size_t i = 0; i < v.size(); ++i) {d = std::min(d, seg_dist(z, v[i], v[(i + 1) % v.size()]));}
          if (d < p_.max_len) {more.insert(n); break;}
        }
      }
    }
    if (more.empty()) {break;}
    for (int n : more) {if (rel.size() < kMaxRel) {rel.insert(n);}}
  }

  if (p_.refine && opt.refine) {
    std::mt19937 rng(p_.seed);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::vector<int> r(rel.begin(), rel.end());
    // best valid candidates of p_.top different homotopy classes (sign patterns)
    auto seeds_of = [&]() {
        std::vector<Candidate> s;
        std::set<std::vector<int>> seen;
        for (const Candidate & c : cands) {
          if (!c.ok) {continue;}
          std::vector<int> key(c.gammas.size());
          for (size_t i = 0; i < key.size(); ++i) {key[i] = (c.gammas[i] > 0) - (c.gammas[i] < 0);}
          if (seen.insert(key).second) {s.push_back(c);}
          if (static_cast<int>(s.size()) == p_.top) {break;}
        }
        if (s.empty()) {s.push_back(cands.front());}
        return s;
      };
    auto seeds = seeds_of();
    for (int it = 0; it < 2; ++it) {
      std::vector<std::vector<double>> G;
      std::vector<double> T;
      for (const Candidate & c : seeds) {
        auto scaled = [&](auto fac) {
            std::vector<double> g = c.gammas;
            for (int n : r) {g[n] = (c.gammas[n] > 0 ? 1.0 : (c.gammas[n] < 0 ? -1.0 : 0.0)) *
                std::abs(c.gammas[n]) * fac();}
            return g;
          };
        if (it == 0 && !r.empty()) {
          for (double fac : {0.3, 0.6, 1.6}) {G.push_back(scaled([fac] {return fac;})); T.push_back(c.theta);}
        }
        if (p_.tune_exit) {
          std::vector<double> dts = it == 0 ? std::vector<double>{-0.4, -0.2, 0.2, 0.4} :
            std::vector<double>{-0.1, 0.1};
          for (double dt : dts) {G.push_back(c.gammas); T.push_back(c.theta + dt);}
        }
        const int nrand = r.empty() ? 0 : (it == 0 ? 5 : 4);
        for (int k = 0; k < nrand; ++k) {
          const double sd = 0.6 / (it + 1);
          G.push_back(scaled([&] {return std::exp(sd * N01(rng));}));
          T.push_back(c.theta + (p_.tune_exit ? 0.15 * N01(rng) : 0.0));
        }
      }
      if (G.empty()) {break;}
      auto ev = evaluate(f, G, T, grid);
      cands.insert(cands.end(), ev.begin(), ev.end());
      std::stable_sort(cands.begin(), cands.end(), by_cost);
      seeds = seeds_of();
    }
  }
  if (p_.speed && p_.refine && opt.refine) {speed_boost(f, cands, grid);}
  return cands;
}

}  // namespace conformal_nav
