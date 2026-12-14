// Speed profile along a path and map importance (C++ port of
// conformal_nav/speed.py and conformal_nav/focus.py).
#include <algorithm>
#include <cmath>
#include <limits>

#include "conformal_nav_planner/core.hpp"

namespace conformal_nav
{

namespace
{
constexpr double kInf = std::numeric_limits<double>::infinity();

// np.gradient on a uniform grid (spacing h)
template<class T>
std::vector<T> gradient(const std::vector<T> & y, double h)
{
  const size_t n = y.size();
  std::vector<T> g(n, T(0));
  if (n < 2) {return g;}
  g[0] = (y[1] - y[0]) / h;
  g[n - 1] = (y[n - 1] - y[n - 2]) / h;
  for (size_t i = 1; i + 1 < n; ++i) {g[i] = (y[i + 1] - y[i - 1]) / (2 * h);}
  return g;
}

// scipy.ndimage.gaussian_filter1d(mode="nearest", truncate=4)
std::vector<double> gauss1d(const std::vector<double> & y, double sigma)
{
  const int n = static_cast<int>(y.size());
  const int r = static_cast<int>(4.0 * sigma + 0.5);
  std::vector<double> w(2 * r + 1);
  double sum = 0.0;
  for (int k = -r; k <= r; ++k) {sum += w[k + r] = std::exp(-0.5 * k * k / (sigma * sigma));}
  for (double & x : w) {x /= sum;}
  std::vector<double> out(n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int k = -r; k <= r; ++k) {out[i] += w[k + r] * y[std::clamp(i + k, 0, n - 1)];}
  }
  return out;
}

std::vector<cd> by_arc(const std::vector<cd> & p, int n)
{
  std::vector<double> s(p.size(), 0.0);
  for (size_t i = 1; i < p.size(); ++i) {s[i] = s[i - 1] + std::abs(p[i] - p[i - 1]);}
  std::vector<cd> out(n);
  size_t k = 0;
  for (int q = 0; q < n; ++q) {
    const double t = s.back() * q / std::max(n - 1, 1);
    while (k + 2 < p.size() && s[k + 1] < t) {++k;}
    const double h = s[k + 1] - s[k];
    out[q] = p[k] + (p[k + 1] - p[k]) * (h > 0 ? std::clamp((t - s[k]) / h, 0.0, 1.0) : 0.0);
  }
  return out;
}
}  // namespace

std::vector<int> SpeedProfile::binding(const SpeedLimits & lim) const
{
  std::vector<int> b(v.size(), 0);
  for (size_t i = 0; i < v.size(); ++i) {
    const bool tight = v[i] >= 0.98 * std::min(v_clear[i], v_curv[i]);
    if (tight && v_clear[i] <= v_curv[i] && v_clear[i] < lim.v_max) {b[i] = 1;}
    if (tight && v_curv[i] < v_clear[i] && v_curv[i] < lim.v_max) {b[i] = 2;}
  }
  return b;
}

std::vector<double> curvature(const std::vector<cd> & p, double ds, double smooth)
{
  const size_t n = p.size();
  if (n < 3) {return std::vector<double>(n, 0.0);}
  auto d = gradient(p, 1.0);
  std::vector<double> th(n);
  th[0] = std::arg(d[0]);
  for (size_t i = 1; i < n; ++i) {               // np.unwrap
    th[i] = th[i - 1] + std::remainder(std::arg(d[i]) - th[i - 1], 2 * M_PI);
  }
  if (smooth > 0) {th = gauss1d(th, std::max(smooth / ds, 0.5));}
  auto k = gradient(th, ds);
  for (double & x : k) {x = std::abs(x);}
  return k;
}

SpeedProfile speed_profile(
  const std::vector<cd> & path, const std::function<double(cd)> & clearance,
  const SpeedLimits & lim, double ds, double smooth)
{
  SpeedProfile P;
  P.points = resample(path, ds);
  const size_t n = P.points.size();
  const double h = path_length(path) / std::max<size_t>(n - 1, 1);
  P.s.resize(n);
  for (size_t i = 0; i < n; ++i) {P.s[i] = h * i;}
  P.d.resize(n);
  for (size_t i = 0; i < n; ++i) {P.d[i] = clearance(P.points[i]);}
  P.kappa = curvature(P.points, h > 0 ? h : ds, smooth);
  P.v_clear.resize(n);
  P.v_curv.resize(n);
  P.v.resize(n);
  for (size_t i = 0; i < n; ++i) {
    P.v_clear[i] = std::clamp(std::sqrt(2 * lim.a_brake * std::max(P.d[i] - lim.margin, 0.0)),
        lim.v_min, lim.v_max);
    P.v_curv[i] = P.kappa[i] > 1e-9 ?
      std::clamp(std::sqrt(lim.a_lat / P.kappa[i]), lim.v_min, lim.v_max) : lim.v_max;
    P.v[i] = std::min(P.v_clear[i], P.v_curv[i]);
  }
  P.v.front() = 0.0;
  P.v.back() = 0.0;
  for (size_t i = 0; i + 1 < n; ++i) {
    P.v[i + 1] = std::min(P.v[i + 1], std::sqrt(P.v[i] * P.v[i] + 2 * lim.a_acc * h));
  }
  for (size_t i = n - 1; i-- > 0; ) {
    P.v[i] = std::min(P.v[i], std::sqrt(P.v[i + 1] * P.v[i + 1] + 2 * lim.a_brake * h));
  }
  P.t.assign(n, 0.0);
  for (size_t i = 0; i + 1 < n; ++i) {
    P.t[i + 1] = P.t[i] + h / std::max(0.5 * (P.v[i] + P.v[i + 1]), 1e-6);
  }
  return P;
}

double polygon_clearance(const std::vector<Body> & bodies, cd z)
{
  double d = kInf;
  for (const Body & b : bodies) {
    for (size_t i = 0; i < b.v.size(); ++i) {d = std::min(d, seg_dist(z, b.v[i], b.v[(i + 1) % b.v.size()]));}
  }
  return d;
}

// ------------------------------------------------------------------ planner: speed mode
void PanelPlanner::speed_boost(
  const LineFrameField & f, std::vector<Candidate> & cands, const Grid * grid) const
{
  auto by_cost = [](const Candidate & a, const Candidate & b) {return a.cost < b.cost;};
  const auto & bodies = f.bodies();
  const auto & holes = f.hole_idx();
  for (int round = 0; round < 2; ++round) {
    if (cands.empty() || !cands.front().ok) {return;}
    const Candidate best = cands.front();
    auto clr = [&](cd z) {return polygon_clearance(bodies, z);};
    const SpeedProfile pr = speed_profile(best.path, clr, p_.limits);
    const auto bind = pr.binding(p_.limits);
    // holes next to the samples where clearance limits the speed
    std::vector<int> slow;
    for (size_t n = 0; n < holes.size(); ++n) {
      const Loop & v = bodies[holes[n]].v;
      bool hit = false;
      for (size_t i = 0; i < pr.v.size() && !hit; ++i) {
        if (bind[i] != 1) {continue;}
        for (size_t k = 0; k < v.size() && !hit; ++k) {
          hit = seg_dist(pr.points[i], v[k], v[(k + 1) % v.size()]) < pr.d[i] + 0.5 * p_.max_len;
        }
      }
      if (hit) {slow.push_back(static_cast<int>(n));}
    }
    if (slow.empty()) {return;}
    std::vector<std::vector<double>> G;
    std::vector<double> T;
    for (int n : slow) {
      for (double fac : {1.4, 2.0, 3.0}) {
        std::vector<double> g = best.gammas;
        if (g[n] == 0.0) {             // no circulation yet: the side the path passes
          cd zc(0.0, 0.0);
          for (const cd & z : bodies[holes[n]].v) {zc += z;}
          zc = f.to_local(zc / double(bodies[holes[n]].v.size()));
          double dmin = kInf, im = 0.0;
          for (const cd & z : best.path) {
            cd q = f.to_local(z);
            if (std::abs(q - zc) < dmin) {dmin = std::abs(q - zc); im = q.imag();}
          }
          g[n] = im > zc.imag() ? -0.3 : 0.3;
        }
        g[n] *= fac;
        G.push_back(g);
        T.push_back(best.theta);
      }
    }
    for (double fac : {1.5, 2.2}) {
      std::vector<double> g = best.gammas;
      for (int n : slow) {g[n] *= fac;}
      G.push_back(g);
      T.push_back(best.theta);
    }
    auto ev = evaluate(f, G, T, grid);
    cands.insert(cands.end(), ev.begin(), ev.end());
    std::stable_sort(cands.begin(), cands.end(), by_cost);
    if (!(cands.front().time < best.time)) {return;}
  }
}

// ------------------------------------------------------------------ focus
std::vector<double> steering(const LineFrameField & f, const Candidate & c, double delta, int n)
{
  const size_t nh = f.hole_idx().size();
  std::vector<double> out(nh, 0.0);
  const auto & src = c.raw.empty() ? c.path : c.raw;
  if (src.size() < 2) {return out;}
  const auto base = by_arc(src, n);
  #pragma omp parallel for schedule(dynamic)
  for (long k = 0; k < static_cast<long>(nh); ++k) {
    std::vector<double> g = c.gammas;
    g.resize(nh, 0.0);
    const double step = delta * std::max(std::abs(g[k]), 0.3);
    g[k] += step;
    auto tr = f.trace(g, c.theta);
    if (!tr.done) {continue;}
    const auto p = by_arc(tr.path, n);
    double m = 0.0;
    for (int i = 0; i < n; ++i) {m = std::max(m, std::abs(p[i] - base[i]));}
    out[k] = m / step;
  }
  return out;
}

std::vector<float> importance(
  const Grid & map, const SpeedProfile & prof, const SpeedLimits & lim,
  const std::vector<Body> * bodies, const std::vector<int> * hole_idx,
  const std::vector<double> * steer, const FocusParams & fp)
{
  const int H = map.H, W = map.W;
  std::vector<float> out(static_cast<size_t>(H) * W, 0.0f);
  const size_t n = prof.points.size();
  if (n == 0) {return out;}
  std::vector<double> prox(n);
  const double span = std::max(lim.v_max - lim.v_min, 1e-9);
  double dmax = 0.0;
  for (size_t i = 0; i < n; ++i) {
    prox[i] = std::clamp(1.0 - (prof.v_clear[i] - lim.v_min) / span, 0.0, 1.0);
    dmax = std::max(dmax, prof.d[i]);
  }
  double smax = 0.0;
  if (steer) {for (double x : *steer) {smax = std::max(smax, x);}}
  const bool use_steer = steer && bodies && hole_idx && smax > 0.0;
  // path bounding box + reach: only cells there can get a value
  double x0 = kInf, y0 = kInf, x1 = -kInf, y1 = -kInf;
  for (const cd & z : prof.points) {
    x0 = std::min(x0, z.real()); x1 = std::max(x1, z.real());
    y0 = std::min(y0, z.imag()); y1 = std::max(y1, z.imag());
  }
  const double reach = std::max(dmax + 3 * fp.sigma, use_steer ? 3 * fp.radius : 0.0);
  int i0, j0, i1, j1;
  map.to_cell(cd(x0 - reach, y0 - reach), i0, j0);
  map.to_cell(cd(x1 + reach, y1 + reach), i1, j1);
  i0 = std::max(i0, 0); j0 = std::max(j0, 0);
  i1 = std::min(i1, H - 1); j1 = std::min(j1, W - 1);
  #pragma omp parallel for schedule(dynamic)
  for (int i = i0; i <= i1; ++i) {
    for (int j = j0; j <= j1; ++j) {
      if (!map.occ[i * W + j]) {continue;}
      bool surf = false;                      // occupied cell next to free space
      for (int di = -1; di <= 1 && !surf; ++di) {
        for (int dj = -1; dj <= 1 && !surf; ++dj) {
          surf = map.in_bounds(i + di, j + dj) && !map.occ[(i + di) * W + j + dj];
        }
      }
      if (!surf) {continue;}
      const cd x = map.origin + map.res * cd(j + 0.5, i + 0.5);
      double v = 0.0, dp = kInf;
      for (size_t k = 0; k < n; ++k) {
        const double r = std::abs(x - prof.points[k]);
        dp = std::min(dp, r);
        if (prox[k] > 0.02) {
          const double gap = std::max(r - prof.d[k], 0.0) / fp.sigma;
          v = std::max(v, prox[k] * std::exp(-0.5 * gap * gap));
        }
      }
      if (use_steer) {
        double dv = kInf;
        int own = -1;
        for (size_t m = 0; m < hole_idx->size(); ++m) {
          for (const cd & z : (*bodies)[(*hole_idx)[m]].v) {
            const double r = std::abs(x - z);
            if (r < dv) {dv = r; own = static_cast<int>(m);}
          }
        }
        if (own >= 0 && dv < 3 * map.res + 0.3) {
          const double q = dp / fp.radius;
          v = std::max(v, fp.w_steer * (*steer)[own] / smax * std::exp(-0.5 * q * q));
        }
      }
      out[i * W + j] = static_cast<float>(v);
    }
  }
  return out;
}

}  // namespace conformal_nav
