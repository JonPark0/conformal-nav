// Tighten a streamline inside its homotopy class (port of conformal_nav/shorten.py).
#include <algorithm>
#include <cmath>
#include <limits>

#include "conformal_nav_planner/core.hpp"

namespace conformal_nav
{

namespace
{
constexpr double kBig = 1e12;   // > any squared distance in cells

// 1-D squared distance transform (Felzenszwalb & Huttenlocher)
void dt1d(const double * f, double * d, int n, std::vector<int> & v, std::vector<double> & z)
{
  const double inf = std::numeric_limits<double>::infinity();
  v.resize(n);
  z.resize(n + 1);
  int k = 0;
  v[0] = 0;
  z[0] = -inf;
  z[1] = inf;
  auto inter = [&](int q, int p) {
      return ((f[q] + double(q) * q) - (f[p] + double(p) * p)) / (2.0 * (q - p));
    };
  for (int q = 1; q < n; ++q) {
    double s = inter(q, v[k]);
    while (s <= z[k]) {
      --k;
      s = inter(q, v[k]);
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = inf;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) {++k;}
    d[q] = double(q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

// Euclidean distance (cells) from every cell to the nearest `feature` cell
std::vector<double> edt(const std::vector<uint8_t> & feature, int W, int H)
{
  std::vector<double> f(feature.size()), d(feature.size());
  for (size_t i = 0; i < f.size(); ++i) {f[i] = feature[i] ? 0.0 : kBig;}
  std::vector<int> v;
  std::vector<double> z;
  std::vector<double> col(H), colo(H);
  for (int j = 0; j < W; ++j) {
    for (int i = 0; i < H; ++i) {col[i] = f[i * W + j];}
    dt1d(col.data(), colo.data(), H, v, z);
    for (int i = 0; i < H; ++i) {d[i * W + j] = colo[i];}
  }
  for (int i = 0; i < H; ++i) {dt1d(d.data() + i * W, f.data() + i * W, W, v, z);}
  for (double & x : f) {x = std::sqrt(x);}
  return f;
}

// min_j f_j + slope * arclength(i, j) along the polyline q
std::vector<double> envelope(const std::vector<double> & f, const std::vector<cd> & q, double slope)
{
  const size_t n = f.size();
  std::vector<double> s(n, 0.0), out(n);
  for (size_t i = 1; i < n; ++i) {s[i] = s[i - 1] + slope * std::abs(q[i] - q[i - 1]);}
  double m = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {m = std::min(m, f[i] - s[i]); out[i] = s[i] + m;}
  m = std::numeric_limits<double>::infinity();
  for (size_t i = n; i-- > 0;) {m = std::min(m, f[i] + s[i]); out[i] = std::min(out[i], m - s[i]);}
  return out;
}
}  // namespace

SDF::SDF(const Grid & g)
: W_(g.W + 2), H_(g.H + 2), res_(g.res), origin_(g.origin - g.res * cd(1.0, 1.0))
{
  std::vector<uint8_t> occ(static_cast<size_t>(W_) * H_, 1), freec(occ.size(), 0);
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {occ[(i + 1) * W_ + (j + 1)] = g.occ[i * g.W + j];}
  }
  for (size_t k = 0; k < occ.size(); ++k) {freec[k] = !occ[k];}
  auto d_out = edt(occ, W_, H_);     // free cells: distance to the nearest obstacle cell
  auto d_in = edt(freec, W_, H_);    // obstacle cells: distance to the nearest free cell
  s_.resize(occ.size());
  for (size_t k = 0; k < occ.size(); ++k) {
    s_[k] = occ[k] ? -(d_in[k] * res_ - 0.5 * res_) : d_out[k] * res_ - 0.5 * res_;
  }
}

double SDF::eval(cd z, cd * grad, const std::vector<double> * field) const
{
  const std::vector<double> & s = field ? *field : s_;
  cd q = (z - origin_) / res_ - cd(0.5, 0.5);
  double x = std::clamp(q.real(), 0.0, W_ - 1.001), y = std::clamp(q.imag(), 0.0, H_ - 1.001);
  int j = static_cast<int>(x), i = static_cast<int>(y);
  double fx = x - j, fy = y - i;
  double s00 = s[i * W_ + j], s01 = s[i * W_ + j + 1];
  double s10 = s[(i + 1) * W_ + j], s11 = s[(i + 1) * W_ + j + 1];
  if (grad) {
    *grad = cd(((s01 - s00) * (1 - fy) + (s11 - s10) * fy) / res_,
        ((s10 - s00) * (1 - fx) + (s11 - s01) * fx) / res_);
  }
  return s00 * (1 - fx) * (1 - fy) + s01 * fx * (1 - fy) + s10 * (1 - fx) * fy + s11 * fx * fy;
}

const std::vector<double> & SDF::cap(double c, double frac)
{
  if (cap_c_ == c) {return cap_;}
  const int K = std::max(1, static_cast<int>(std::ceil(c / res_)));
  std::vector<double> T(s_.size());
  for (size_t k = 0; k < s_.size(); ++k) {T[k] = std::max(s_[k], 0.0);}
  // every cell whose SDF is >= r (r = k * res, k <= K) is the centre of a free
  // ball of radius r: stamp r onto the cells of that ball
  for (int i = 0; i < H_; ++i) {
    for (int j = 0; j < W_; ++j) {
      int R = std::min(K, static_cast<int>(std::floor(s_[i * W_ + j] / res_ + 1e-9)));
      for (int di = -R; di <= R; ++di) {
        for (int dj = -R; dj <= R; ++dj) {
          int a = i + di, b = j + dj;
          if (a < 0 || b < 0 || a >= H_ || b >= W_) {continue;}
          if (di * di + dj * dj > R * R) {continue;}
          T[a * W_ + b] = std::max(T[a * W_ + b], R * res_);
        }
      }
    }
  }
  cap_.resize(s_.size());
  for (size_t k = 0; k < s_.size(); ++k) {
    cap_[k] = s_[k] > 0 ? std::min(c, frac * T[k] - 0.5 * res_) : c;
  }
  cap_c_ = c;
  return cap_;
}

double path_length(const std::vector<cd> & p)
{
  double L = 0.0;
  for (size_t i = 0; i + 1 < p.size(); ++i) {L += std::abs(p[i + 1] - p[i]);}
  return L;
}

std::vector<cd> resample(const std::vector<cd> & p, double ds)
{
  std::vector<double> s(p.size(), 0.0);
  for (size_t i = 1; i < p.size(); ++i) {s[i] = s[i - 1] + std::abs(p[i] - p[i - 1]);}
  const int n = std::max(static_cast<int>(std::ceil(s.back() / ds)), 2);
  std::vector<cd> out;
  out.reserve(n + 1);
  size_t k = 0;
  for (int q = 0; q <= n; ++q) {
    double t = s.back() * q / n;
    while (k + 2 < p.size() && s[k + 1] < t) {++k;}
    double h = s[k + 1] - s[k];
    double u = h > 0 ? std::clamp((t - s[k]) / h, 0.0, 1.0) : 0.0;
    out.push_back(p[k] + (p[k + 1] - p[k]) * u);
  }
  out.front() = p.front();
  out.back() = p.back();
  return out;
}

std::vector<cd> shorten(const std::vector<cd> & path, SDF & sdf, double clearance)
{
  if (path.size() < 3 || clearance <= 0) {return path;}
  const double levels[3] = {0.15, 0.075, 0.0375};
  const int iters = 600;
  const double alpha = 0.9, tol = 1e-4, slope = 0.5;
  const double res = sdf.res();
  const cd A = path.front(), B = path.back();
  const double sA = std::max(0.0, sdf.eval(A)), sB = std::max(0.0, sdf.eval(B));
  const std::vector<double> & capf = sdf.cap(clearance);
  double floor_ = 0.5 * res;
  for (const cd & z : resample(path, 0.25 * res)) {floor_ = std::min(floor_, sdf.eval(z));}
  floor_ = std::max(0.0, floor_);

  auto target = [&](const std::vector<cd> & q) {
      std::vector<double> f(q.size());
      for (size_t i = 0; i < q.size(); ++i) {f[i] = sdf.eval(q[i], nullptr, &capf);}
      f.front() = std::min(f.front(), sA);
      f.back() = std::min(f.back(), sB);
      f = envelope(f, q, slope);
      for (double & x : f) {x = std::max(x, floor_);}
      return f;
    };
  double ds = levels[0];
  auto project = [&](std::vector<cd> & q, int passes) {
      for (int it = 0; it < passes; ++it) {
        auto c = target(q);
        bool any = false;
        for (size_t i = 1; i + 1 < q.size(); ++i) {
          cd g;
          double v = sdf.eval(q[i], &g);
          if (v < c[i]) {
            any = true;
            q[i] += std::min(c[i] - v, 0.5 * ds) * g / std::max(std::abs(g), 1e-9);
          }
        }
        if (!any) {break;}
      }
    };
  auto valid = [&](const std::vector<cd> & q, bool final) {
      auto c = target(q);
      for (size_t i = 0; i < q.size(); ++i) {
        double v = sdf.eval(q[i]);
        if (v < c[i] - res || v < 0.5 * floor_) {return false;}
      }
      auto fine = resample(q, 0.25 * res);
      auto cf = target(fine);
      for (size_t i = 0; i < fine.size(); ++i) {
        double v = sdf.eval(fine[i]);
        if (final ? (v < cf[i] - res || v < 0.5 * floor_) : v < -0.25 * ds) {return false;}
      }
      return true;
    };

  std::vector<cd> best = path, p = path;
  for (int lev = 0; lev < 3; ++lev) {
    ds = levels[lev];
    p = resample(p, ds);
    double L0 = path_length(p);
    std::vector<cd> mid(p.size());
    for (int it = 0; it < iters; ++it) {
      for (size_t i = 1; i + 1 < p.size(); ++i) {mid[i] = 0.5 * (p[i - 1] + p[i + 1]);}
      for (size_t i = 1; i + 1 < p.size(); ++i) {p[i] += alpha * (mid[i] - p[i]);}
      project(p, 2);
      if (it % 20 == 19) {
        double L = path_length(p);
        if (L0 - L < tol * L) {break;}
        L0 = L;
      }
    }
    project(p, 20);
    const bool final = lev == 2;
    if (!valid(p, final)) {break;}
    if (final && path_length(p) < path_length(path)) {best = p;}
  }
  return best;
}

}  // namespace conformal_nav
