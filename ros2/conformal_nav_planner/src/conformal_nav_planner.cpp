#include "conformal_nav_planner/conformal_nav_planner.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "nav2_core/planner_exceptions.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/static_layer.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace conformal_nav_planner
{

using nav2_util::declare_parameter_if_not_declared;

namespace
{
uint64_t fnv(const std::vector<uint8_t> & v, uint64_t h = 1469598103934665603ULL)
{
  for (uint8_t b : v) {h = (h ^ b) * 1099511628211ULL;}
  return h;
}

cd centroid(const conformal_nav::Loop & l)
{
  cd c = 0.0;
  for (const cd & z : l) {c += z;}
  return c / static_cast<double>(l.size());
}
}  // namespace

conformal_nav::Grid gridFromCostmap(
  const nav2_costmap_2d::Costmap2D & cm, const GridOptions & opt,
  int i0, int j0, int i1, int j1)
{
  const int W = static_cast<int>(cm.getSizeInCellsX());
  const int H = static_cast<int>(cm.getSizeInCellsY());
  i0 = std::max(i0, 0); j0 = std::max(j0, 0);
  i1 = std::min(i1, H); j1 = std::min(j1, W);
  conformal_nav::Grid g;
  g.W = std::max(0, j1 - j0);
  g.H = std::max(0, i1 - i0);
  g.res = cm.getResolution();
  g.origin = cd(cm.getOriginX() + j0 * g.res, cm.getOriginY() + i0 * g.res);
  g.occ.resize(static_cast<size_t>(g.W) * g.H);
  const unsigned char * c = cm.getCharMap();
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {
      unsigned char v = c[(i + i0) * W + (j + j0)];
      bool unknown = v == nav2_costmap_2d::NO_INFORMATION;
      g.occ[i * g.W + j] = unknown ? !opt.allow_unknown : v >= opt.lethal_cost;
    }
  }
  return g;
}

void ConformalNavPlanner::configure(
  const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
  std::shared_ptr<tf2_ros::Buffer>, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros)
{
  auto node = parent.lock();
  if (!node) {throw std::runtime_error("ConformalNavPlanner: parent node expired");}
  name_ = name;
  costmap_ros_ = costmap_ros;
  global_frame_ = costmap_ros->getGlobalFrameID();
  logger_ = node->get_logger();
  clock_ = node->get_clock();

  auto p = [&](const std::string & k, const rclcpp::ParameterValue & v) {
      declare_parameter_if_not_declared(node, name + "." + k, v);
      return node->get_parameter(name + "." + k);
    };
  params_.max_len = p("panel_length", rclcpp::ParameterValue(0.25)).as_double();
  params_.w_curv = p("curvature_weight", rclcpp::ParameterValue(0.2)).as_double();
  params_.min_clear = p("min_clearance", rclcpp::ParameterValue(0.0)).as_double();
  params_.corridor = p("corridor", rclcpp::ParameterValue(0.25)).as_double();
  params_.tune_exit = p("tune_exit", rclcpp::ParameterValue(true)).as_bool();
  params_.refine = p("refine", rclcpp::ParameterValue(true)).as_bool();
  params_.shorten = p("shorten_clearance", rclcpp::ParameterValue(0.2)).as_double();
  params_.hybrid = p("hybrid_homotopy", rclcpp::ParameterValue(true)).as_bool();
  grid_opt_.lethal_cost = p("lethal_cost", rclcpp::ParameterValue(253)).as_int();
  grid_opt_.allow_unknown = p("allow_unknown", rclcpp::ParameterValue(true)).as_bool();
  window_margin_ = p("window_margin", rclcpp::ParameterValue(3.0)).as_double();
  live_ = p("live", rclcpp::ParameterValue(true)).as_bool();
  use_static_layer_ = p("use_static_layer", rclcpp::ParameterValue(true)).as_bool();
  use_heading_ = p("use_heading", rclcpp::ParameterValue(true)).as_bool();
  auto & lim = params_.limits;
  params_.speed = p("speed.enabled", rclcpp::ParameterValue(false)).as_bool();
  lim.v_max = p("speed.v_max", rclcpp::ParameterValue(lim.v_max)).as_double();
  lim.a_acc = p("speed.a_acc", rclcpp::ParameterValue(lim.a_acc)).as_double();
  lim.a_brake = p("speed.a_brake", rclcpp::ParameterValue(lim.a_brake)).as_double();
  lim.a_lat = p("speed.a_lat", rclcpp::ParameterValue(lim.a_lat)).as_double();
  lim.margin = p("speed.margin", rclcpp::ParameterValue(lim.margin)).as_double();
  lim.v_min = p("speed.v_min", rclcpp::ParameterValue(lim.v_min)).as_double();
  publish_mask_ = p("speed.publish_mask", rclcpp::ParameterValue(true)).as_bool();
  mask_width_ = p("speed.mask_width", rclcpp::ParameterValue(0.3)).as_double();
  publish_importance_ = p("focus.publish_importance", rclcpp::ParameterValue(true)).as_bool();
  focus_margin_ = p("focus.margin", rclcpp::ParameterValue(2.0)).as_double();
  if (params_.speed) {
    auto latched = rclcpp::QoS(1).transient_local().reliable();
    if (publish_mask_) {
      mask_pub_ = node->create_publisher<nav_msgs::msg::OccupancyGrid>(name + "/speed_mask", latched);
      info_pub_ = node->create_publisher<nav2_msgs::msg::CostmapFilterInfo>(
        name + "/speed_filter_info", latched);
    }
    if (publish_importance_) {
      imp_pub_ = node->create_publisher<nav_msgs::msg::OccupancyGrid>(name + "/importance", latched);
    }
  }
  RCLCPP_INFO(
    logger_, "%s: panel_length %.2f, lethal_cost %d, window_margin %.1f",
    name_.c_str(), params_.max_len, grid_opt_.lethal_cost, window_margin_);
}

void ConformalNavPlanner::cleanup()
{
  costmap_ros_.reset();
  cache_ = Live();
}

// Window cells that are obstacles in the STATIC layer (lethal, inflated by the
// inscribed radius like the inflation layer does). Without a usable static layer
// the whole window counts as static.
conformal_nav::Grid ConformalNavPlanner::staticGrid(
  const nav2_costmap_2d::Costmap2D & master, const conformal_nav::Grid & g)
{
  if (!use_static_layer_) {return g;}
  auto * layered = costmap_ros_->getLayeredCostmap();
  std::shared_ptr<nav2_costmap_2d::StaticLayer> sl;
  for (auto & l : *layered->getPlugins()) {
    if ((sl = std::dynamic_pointer_cast<nav2_costmap_2d::StaticLayer>(l))) {break;}
  }
  if (!sl || sl->getSizeInCellsX() != master.getSizeInCellsX() ||
    sl->getSizeInCellsY() != master.getSizeInCellsY())
  {
    return g;
  }
  const int W = static_cast<int>(master.getSizeInCellsX());
  const unsigned char * c = sl->getCharMap();
  const double res = master.getResolution();
  const int i0 = cache_.i0, j0 = cache_.j0;
  const double r = layered->getInscribedRadius();
  const int R = static_cast<int>(std::floor(r / res + 1e-9));
  conformal_nav::Grid st = g;
  std::fill(st.occ.begin(), st.occ.end(), 0);
  bool any = false;
  for (int i = -R; i < g.H + R; ++i) {
    for (int j = -R; j < g.W + R; ++j) {
      int mi = i + i0, mj = j + j0;
      if (mi < 0 || mj < 0 || mi >= static_cast<int>(master.getSizeInCellsY()) || mj >= W) {continue;}
      if (c[mi * W + mj] != nav2_costmap_2d::LETHAL_OBSTACLE) {continue;}
      any = true;
      for (int di = -R; di <= R; ++di) {
        for (int dj = -R; dj <= R; ++dj) {
          int a = i + di, b = j + dj;
          if (a < 0 || b < 0 || a >= g.H || b >= g.W || (di * di + dj * dj) * res * res > r * r + 1e-12) {continue;}
          st.occ[a * g.W + b] = 1;
        }
      }
    }
  }
  return any ? st : g;
}

// Cached static system + block update for what is new + warm start.
// Returns no candidates when the live path does not apply (caller plans cold).
std::vector<conformal_nav::Candidate> ConformalNavPlanner::planLive(
  const nav2_costmap_2d::Costmap2D & cm, cd A, cd B, double yaw, int sx, int sy, int gx, int gy)
{
  using conformal_nav::Body;
  using conformal_nav::Grid;
  const double res = cm.getResolution();
  const int m = static_cast<int>(std::ceil(std::max(window_margin_, 1.0) / res));
  // window: kept while the goal is the same and the robot stays well inside it
  const int in = static_cast<int>(std::ceil(0.5 / res));
  bool keep = cache_.valid && std::abs(B - cache_.goal) < res &&
    sy >= cache_.i0 + in && sy < cache_.i1 - in && sx >= cache_.j0 + in && sx < cache_.j1 - in;
  if (!keep) {
    cache_ = Live();
    cache_.goal = B;
    cache_.i0 = std::min(sy, gy) - m; cache_.i1 = std::max(sy, gy) + 1 + m;
    cache_.j0 = std::min(sx, gx) - m; cache_.j1 = std::max(sx, gx) + 1 + m;
    cache_.i0 = std::max(cache_.i0, 0); cache_.j0 = std::max(cache_.j0, 0);
    cache_.i1 = std::min(cache_.i1, static_cast<int>(cm.getSizeInCellsY()));
    cache_.j1 = std::min(cache_.j1, static_cast<int>(cm.getSizeInCellsX()));
  }
  Grid g = gridFromCostmap(cm, grid_opt_, cache_.i0, cache_.j0, cache_.i1, cache_.j1);
  Grid st = staticGrid(cm, g);
  int ai, aj, bi, bj;
  st.to_cell(A, ai, aj);
  st.to_cell(B, bi, bj);
  if (st.occupied(ai, aj) || st.occupied(bi, bj)) {return {};}

  // static system: rebuilt only when the static grid of the window changed
  const uint64_t h = fnv(st.occ, static_cast<uint64_t>(st.W) * 1000003ULL + st.H);
  stats_.static_reused = cache_.system && h == cache_.hash &&
    conformal_nav::point_in_polygon(A, cache_.bodies.front().v);
  if (!stats_.static_reused) {
    cache_.bodies = conformal_nav::bodies_from_grid(st, A, params_.max_len);
    if (cache_.bodies.empty() || !cache_.bodies.front().outer) {return {};}
    cache_.system = std::make_shared<conformal_nav::PanelSystem>(cache_.bodies);
    cache_.hash = h;
  }

  // what the master costmap has on top of the static grid: separate bodies.
  // Cells within one cell of a static obstacle are left to the occupancy check.
  std::vector<uint8_t> dyn(g.occ.size(), 0);
  for (int i = 0; i < g.H; ++i) {
    for (int j = 0; j < g.W; ++j) {
      if (!g.occ[i * g.W + j] || st.occ[i * g.W + j]) {continue;}
      bool near_static = false;
      for (int di = -1; di <= 1 && !near_static; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
          if (st.occupied(i + di, j + dj)) {near_static = true; break;}
        }
      }
      dyn[i * g.W + j] = !near_static;
    }
  }
  std::vector<Body> dyn_bodies;
  std::vector<uint8_t> seen(dyn.size(), 0);
  for (int k = 0; k < static_cast<int>(dyn.size()); ++k) {
    if (!dyn[k] || seen[k]) {continue;}
    Grid blob = g;                     // blob = the "free component" of the inverted mask
    for (size_t q = 0; q < dyn.size(); ++q) {blob.occ[q] = !dyn[q];}
    auto comp = conformal_nav::free_component(blob, k / g.W, k % g.W);
    bool touches = false;
    for (size_t q = 0; q < comp.size(); ++q) {
      if (!comp[q]) {continue;}
      seen[q] = 1;
      int i = static_cast<int>(q) / g.W, j = static_cast<int>(q) % g.W;
      for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
          if (st.occupied(i + di, j + dj)) {touches = true;}
        }
      }
    }
    if (touches) {return {};}         // merged with a wall: plan cold
    for (size_t q = 0; q < dyn.size(); ++q) {blob.occ[q] = !comp[q];}
    auto loops = conformal_nav::bodies_from_grid(
      blob, g.origin + g.res * cd(k % g.W + 0.5, k / g.W + 0.5), params_.max_len);
    if (loops.empty()) {continue;}
    Body b = loops.front();
    b.outer = false;
    if (conformal_nav::point_in_polygon(A, b.v) || conformal_nav::point_in_polygon(B, b.v)) {return {};}
    dyn_bodies.push_back(b);
  }
  stats_.n_dynamic = static_cast<int>(dyn_bodies.size());
  std::vector<Body> bodies = cache_.bodies;
  bodies.insert(bodies.end(), dyn_bodies.begin(), dyn_bodies.end());
  std::unique_ptr<conformal_nav::DynamicSystem> dsys;
  if (!dyn_bodies.empty()) {
    dsys = std::make_unique<conformal_nav::DynamicSystem>(cache_.system, dyn_bodies);
  }
  const conformal_nav::SystemSolver * sys = dsys ? static_cast<const conformal_nav::SystemSolver *>(dsys.get()) :
    cache_.system.get();

  // warm start: previous circulation of the same hole (matched by centroid),
  // both signs for holes that are new near the previous path
  std::vector<int> holes;
  for (size_t k = 0; k < bodies.size(); ++k) {if (!bodies[k].outer) {holes.push_back(static_cast<int>(k));}}
  conformal_nav::PlanOptions opt;
  opt.system = sys;
  double theta0 = 0.0;
  if (use_heading_) {
    theta0 = std::clamp(std::remainder(yaw - std::arg(B - A), 2 * M_PI), -1.2, 1.2);
  }
  if (!cache_.path.empty()) {
    std::vector<double> base(holes.size(), 0.0);
    std::vector<int> fresh;
    for (size_t n = 0; n < holes.size(); ++n) {
      cd c = centroid(bodies[holes[n]].v);
      double best = 0.5;
      int match = -1;
      for (size_t q = 0; q < cache_.centroid.size(); ++q) {
        if (std::abs(c - cache_.centroid[q]) < best) {best = std::abs(c - cache_.centroid[q]); match = static_cast<int>(q);}
      }
      if (match >= 0) {
        base[n] = cache_.gamma[match];
        continue;
      }
      double d = 1e9;
      for (const cd & z : cache_.path) {
        for (const cd & v : bodies[holes[n]].v) {d = std::min(d, std::abs(z - v));}
      }
      if (d < 1.0 && fresh.size() < 4) {fresh.push_back(static_cast<int>(n));}
    }
    for (size_t mask = 0; mask < (size_t(1) << fresh.size()); ++mask) {
      std::vector<double> gm = base;
      for (size_t b = 0; b < fresh.size(); ++b) {gm[fresh[b]] = (mask >> b & 1) ? -1.0 : 1.0;}
      for (double dt : {0.0, -0.15, 0.15}) {opt.init.emplace_back(gm, theta0 + dt);}
      for (double f : {0.7, 1.4}) {
        std::vector<double> gs = gm;
        for (double & x : gs) {x *= f;}
        opt.init.emplace_back(gs, theta0);
      }
    }
    for (size_t n = 0; n < holes.size(); ++n) {if (base[n] != 0.0) {opt.rel.push_back(static_cast<int>(n));}}
    opt.rel.insert(opt.rel.end(), fresh.begin(), fresh.end());
    opt.use_rel = true;
    opt.refine = false;
  } else if (use_heading_) {
    opt.init.emplace_back(std::vector<double>(holes.size(), 0.0), theta0);
  }
  conformal_nav::PanelPlanner planner(params_);
  auto cands = planner.plan(bodies, A, B, &g, opt);
  stats_.warm = !opt.use_rel ? false : (!cands.empty() && cands.front().ok);
  if (cands.empty() || !cands.front().ok) {
    conformal_nav::PlanOptions cold;
    cold.system = sys;
    cands = planner.plan(bodies, A, B, &g, cold);
    stats_.warm = false;
  }
  if (cands.empty() || !cands.front().ok) {return cands;}
  conformal_nav::Candidate & best = cands.front();
  cache_.centroid.clear();
  cache_.gamma.clear();
  for (size_t n = 0; n < holes.size(); ++n) {
    cache_.centroid.push_back(centroid(bodies[holes[n]].v));
    cache_.gamma.push_back(n < best.gammas.size() ? best.gammas[n] : 0.0);
  }
  cache_.path = best.path;
  cache_.valid = true;
  if (params_.shorten > 0) {
    conformal_nav::SDF sdf(g);
    auto p = conformal_nav::shorten(best.path, sdf, params_.shorten);
    bool keep = p != best.path;
    if (keep && params_.speed) {          // keep the tight path only if faster
      auto clr = [&sdf](cd z) {return std::max(sdf.eval(z), 0.0);};
      keep = conformal_nav::speed_profile(p, clr, params_.limits).time() <
        conformal_nav::speed_profile(best.path, clr, params_.limits).time();
    }
    if (keep) {best.stream = best.path; best.path = p; best.length = conformal_nav::path_length(p);}
  }
  return cands;
}
void ConformalNavPlanner::activate()
{
  if (mask_pub_) {mask_pub_->on_activate();}
  if (info_pub_) {info_pub_->on_activate();}
  if (imp_pub_) {imp_pub_->on_activate();}
}

void ConformalNavPlanner::deactivate()
{
  if (mask_pub_) {mask_pub_->on_deactivate();}
  if (info_pub_) {info_pub_->on_deactivate();}
  if (imp_pub_) {imp_pub_->on_deactivate();}
}

// Speed profile of `path` (clearance from the planning grid), then
//  - speed_mask: OccupancyGrid in the costmap frame for Nav2's SpeedFilter
//    (type SPEED_FILTER_PERCENT): a strip of half-width mask_width along the
//    path holds 100 * min(v_clear, v_curv) / v_max (0 = no limit elsewhere).
//    The acceleration ramps are left to the controller.
//  - importance: OccupancyGrid (0..100) of the obstacle surfaces near the path
//    that matter for it (conformal_nav/focus.py, proximity term), for SLAM.
void ConformalNavPlanner::publishFocus(const nav2_costmap_2d::Costmap2D & cm, const std::vector<cd> & path)
{
  double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
  for (const cd & z : path) {
    x0 = std::min(x0, z.real()); x1 = std::max(x1, z.real());
    y0 = std::min(y0, z.imag()); y1 = std::max(y1, z.imag());
  }
  const double res = cm.getResolution();
  const int j0 = static_cast<int>(std::floor((x0 - focus_margin_ - cm.getOriginX()) / res));
  const int i0 = static_cast<int>(std::floor((y0 - focus_margin_ - cm.getOriginY()) / res));
  const int j1 = static_cast<int>(std::ceil((x1 + focus_margin_ - cm.getOriginX()) / res));
  const int i1 = static_cast<int>(std::ceil((y1 + focus_margin_ - cm.getOriginY()) / res));
  conformal_nav::Grid g = gridFromCostmap(cm, grid_opt_, i0, j0, i1, j1);
  conformal_nav::SDF sdf(g);
  auto clr = [&sdf](cd z) {return std::max(sdf.eval(z), 0.0);};
  profile_ = conformal_nav::speed_profile(path, clr, params_.limits);
  const auto & P = profile_;
  const auto stamp = clock_->now();
  auto header_grid = [&](nav_msgs::msg::OccupancyGrid & m, const conformal_nav::Grid & gg) {
      m.header.frame_id = global_frame_;
      m.header.stamp = stamp;
      m.info.resolution = static_cast<float>(gg.res);
      m.info.width = gg.W;
      m.info.height = gg.H;
      m.info.origin.position.x = gg.origin.real();
      m.info.origin.position.y = gg.origin.imag();
      m.info.origin.orientation.w = 1.0;
      m.data.assign(static_cast<size_t>(gg.W) * gg.H, 0);
    };
  if (mask_pub_ && mask_pub_->is_activated()) {
    // whole costmap, so that the SpeedFilter sees one mask for any robot position
    conformal_nav::Grid full;
    full.W = static_cast<int>(cm.getSizeInCellsX());
    full.H = static_cast<int>(cm.getSizeInCellsY());
    full.res = res;
    full.origin = cd(cm.getOriginX(), cm.getOriginY());
    nav_msgs::msg::OccupancyGrid m;
    header_grid(m, full);
    const int r = static_cast<int>(std::ceil(mask_width_ / res));
    for (size_t k = 0; k < P.points.size(); ++k) {
      const double v = std::min(P.v_clear[k], P.v_curv[k]);
      const int8_t pct = static_cast<int8_t>(std::clamp(std::lround(100.0 * v / params_.limits.v_max), 1L, 100L));
      int ci, cj;
      full.to_cell(P.points[k], ci, cj);
      for (int di = -r; di <= r; ++di) {
        for (int dj = -r; dj <= r; ++dj) {
          if (di * di + dj * dj > r * r || !full.in_bounds(ci + di, cj + dj)) {continue;}
          int8_t & c = m.data[(ci + di) * full.W + cj + dj];
          c = c == 0 ? pct : std::min(c, pct);
        }
      }
    }
    mask_pub_->publish(m);
    nav2_msgs::msg::CostmapFilterInfo info;
    info.header = m.header;
    info.type = 1;                                  // SPEED_FILTER_PERCENT
    info.filter_mask_topic = mask_pub_->get_topic_name();
    info.base = 0.0f;
    info.multiplier = 1.0f;
    info_pub_->publish(info);
  }
  if (imp_pub_ && imp_pub_->is_activated()) {
    GridOptions lethal = grid_opt_;
    lethal.lethal_cost = nav2_costmap_2d::LETHAL_OBSTACLE;
    conformal_nav::Grid occ = gridFromCostmap(cm, lethal, i0, j0, i1, j1);
    auto imp = conformal_nav::importance(occ, P, params_.limits);
    nav_msgs::msg::OccupancyGrid m;
    header_grid(m, occ);
    for (size_t c = 0; c < imp.size(); ++c) {m.data[c] = static_cast<int8_t>(std::lround(100.0 * imp[c]));}
    imp_pub_->publish(m);
  }
}

nav_msgs::msg::Path ConformalNavPlanner::createPlan(
  const geometry_msgs::msg::PoseStamped & start,
  const geometry_msgs::msg::PoseStamped & goal,
  std::function<bool()> cancel_checker)
{
  nav2_costmap_2d::Costmap2D * cm = costmap_ros_->getCostmap();
  const cd A(start.pose.position.x, start.pose.position.y);
  const cd B(goal.pose.position.x, goal.pose.position.y);
  unsigned int sx, sy, gx, gy;
  if (!cm->worldToMap(A.real(), A.imag(), sx, sy)) {
    throw nav2_core::StartOutsideMapBounds("start is outside the costmap");
  }
  if (!cm->worldToMap(B.real(), B.imag(), gx, gy)) {
    throw nav2_core::GoalOutsideMapBounds("goal is outside the costmap");
  }
  nav_msgs::msg::Path path;
  path.header.stamp = clock_->now();
  path.header.frame_id = global_frame_;
  if (std::abs(B - A) < cm->getResolution()) {
    path.poses.push_back(start);
    path.poses.back().pose.orientation = goal.pose.orientation;
    return path;
  }

  std::vector<conformal_nav::Candidate> cands;
  {
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(cm->getMutex()));
    const int H = static_cast<int>(cm->getSizeInCellsY());
    const int W = static_cast<int>(cm->getSizeInCellsX());
    const int i_lo = std::min(sy, gy), i_hi = std::max(sy, gy) + 1;
    const int j_lo = std::min(sx, gx), j_hi = std::max(sx, gx) + 1;
    int m = window_margin_ > 0 ? static_cast<int>(std::ceil(window_margin_ / cm->getResolution())) :
      std::max(H, W);
    conformal_nav::PanelPlanner planner(params_);
    stats_ = LiveStats();
    if (live_) {
      conformal_nav::Grid g0 = gridFromCostmap(*cm, grid_opt_, sy, sx, sy + 1, sx + 1);
      if (g0.occ[0]) {throw nav2_core::StartOccupied("start is in an obstacle");}
      conformal_nav::Grid g1 = gridFromCostmap(*cm, grid_opt_, gy, gx, gy + 1, gx + 1);
      if (g1.occ[0]) {throw nav2_core::GoalOccupied("goal is in an obstacle");}
      if (cancel_checker && cancel_checker()) {
        throw nav2_core::PlannerCancelled("planner was cancelled");
      }
      const double yaw = 2.0 * std::atan2(start.pose.orientation.z, start.pose.orientation.w);
      cands = planLive(*cm, A, B, yaw, sx, sy, gx, gy);
      stats_.live = !cands.empty() && cands.front().ok;
      if (!stats_.live) {cache_ = Live();}
    }
    while (!stats_.live) {
      if (cancel_checker && cancel_checker()) {
        throw nav2_core::PlannerCancelled("planner was cancelled");
      }
      // Local window around A-B; its border acts as a wall (outer body).
      conformal_nav::Grid g = gridFromCostmap(*cm, grid_opt_, i_lo - m, j_lo - m, i_hi + m, j_hi + m);
      int ai, aj, bi, bj;
      g.to_cell(A, ai, aj);
      g.to_cell(B, bi, bj);
      if (g.occupied(ai, aj)) {throw nav2_core::StartOccupied("start is in an obstacle");}
      if (g.occupied(bi, bj)) {throw nav2_core::GoalOccupied("goal is in an obstacle");}
      const bool whole = g.W >= W && g.H >= H;
      auto comp = conformal_nav::free_component(g, ai, aj);
      if (comp[bi * g.W + bj]) {
        cands = planner.plan(g, A, B);
        if (!cands.empty() && cands.front().ok) {break;}
      }
      if (whole) {break;}
      m *= 2;
      RCLCPP_DEBUG(logger_, "%s: widening window to %d cells", name_.c_str(), m);
    }
    if (params_.speed && !cands.empty() && cands.front().ok) {publishFocus(*cm, cands.front().path);}
  }
  if (cands.empty() || !cands.front().ok) {
    throw nav2_core::NoValidPathCouldBeFound("no streamline from start reaches the goal");
  }

  const auto & p = cands.front().path;
  for (size_t i = 0; i < p.size(); ++i) {
    geometry_msgs::msg::PoseStamped ps;
    ps.header = path.header;
    ps.pose.position.x = p[i].real();
    ps.pose.position.y = p[i].imag();
    if (i + 1 == p.size()) {
      ps.pose.orientation = goal.pose.orientation;
    } else {
      double yaw = std::arg(p[i + 1] - p[i]);
      ps.pose.orientation.z = std::sin(0.5 * yaw);
      ps.pose.orientation.w = std::cos(0.5 * yaw);
    }
    path.poses.push_back(ps);
  }
  return path;
}

}  // namespace conformal_nav_planner

PLUGINLIB_EXPORT_CLASS(conformal_nav_planner::ConformalNavPlanner, nav2_core::GlobalPlanner)
