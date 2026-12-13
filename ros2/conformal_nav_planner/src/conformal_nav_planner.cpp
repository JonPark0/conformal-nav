#include "conformal_nav_planner/conformal_nav_planner.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "nav2_core/planner_exceptions.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace conformal_nav_planner
{

using conformal_nav::cd;
using nav2_util::declare_parameter_if_not_declared;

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
  grid_opt_.lethal_cost = p("lethal_cost", rclcpp::ParameterValue(253)).as_int();
  grid_opt_.allow_unknown = p("allow_unknown", rclcpp::ParameterValue(true)).as_bool();
  window_margin_ = p("window_margin", rclcpp::ParameterValue(3.0)).as_double();
  RCLCPP_INFO(
    logger_, "%s: panel_length %.2f, lethal_cost %d, window_margin %.1f",
    name_.c_str(), params_.max_len, grid_opt_.lethal_cost, window_margin_);
}

void ConformalNavPlanner::cleanup() {costmap_ros_.reset();}
void ConformalNavPlanner::activate() {}
void ConformalNavPlanner::deactivate() {}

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
    while (true) {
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
