// Nav2 global planner plugin: conformal_nav_planner/ConformalNavPlanner
#pragma once

#include <memory>
#include <string>

#include "conformal_nav_planner/core.hpp"
#include "nav2_core/global_planner.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

namespace conformal_nav_planner
{

struct GridOptions
{
  int lethal_cost = 253;      // cost >= this is an obstacle (253 = inscribed)
  bool allow_unknown = true;  // NO_INFORMATION (255) is free
};

// Costmap window [i0, i1) x [j0, j1) -> occupancy grid in world coordinates.
conformal_nav::Grid gridFromCostmap(
  const nav2_costmap_2d::Costmap2D & cm, const GridOptions & opt,
  int i0, int j0, int i1, int j1);

class ConformalNavPlanner : public nav2_core::GlobalPlanner
{
public:
  ConformalNavPlanner() = default;
  ~ConformalNavPlanner() override = default;

  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
    std::shared_ptr<tf2_ros::Buffer> tf,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;
  void cleanup() override;
  void activate() override;
  void deactivate() override;

  nav_msgs::msg::Path createPlan(
    const geometry_msgs::msg::PoseStamped & start,
    const geometry_msgs::msg::PoseStamped & goal,
    std::function<bool()> cancel_checker) override;

private:
  std::string name_, global_frame_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  rclcpp::Logger logger_{rclcpp::get_logger("ConformalNavPlanner")};
  rclcpp::Clock::SharedPtr clock_;
  conformal_nav::PlannerParams params_;
  GridOptions grid_opt_;
  double window_margin_ = 3.0;
};

}  // namespace conformal_nav_planner
