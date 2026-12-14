// Nav2 global planner plugin: conformal_nav_planner/ConformalNavPlanner
#pragma once

#include <memory>
#include <string>

#include "conformal_nav_planner/core.hpp"
#include "nav2_core/global_planner.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_msgs/msg/costmap_filter_info.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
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

using conformal_nav::cd;

// Costmap window [i0, i1) x [j0, j1) -> occupancy grid in world coordinates.
conformal_nav::Grid gridFromCostmap(
  const nav2_costmap_2d::Costmap2D & cm, const GridOptions & opt,
  int i0, int j0, int i1, int j1);

// What the last createPlan() reused (for tests and diagnostics)
struct LiveStats
{
  bool live = false;            // live path taken (cached static system)
  bool static_reused = false;   // static factorisation reused from the previous call
  bool warm = false;            // a warm-start candidate was accepted
  int n_dynamic = 0;            // moving / new obstacles added by block update
};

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

  const LiveStats & lastStats() const {return stats_;}
  // speed profile of the last plan (empty unless speed.enabled)
  const conformal_nav::SpeedProfile & lastProfile() const {return profile_;}

private:
  struct Live
  {
    bool valid = false;
    cd goal;
    int i0 = 0, j0 = 0, i1 = 0, j1 = 0;          // window (costmap cells)
    uint64_t hash = 0;                           // static grid of the window
    std::vector<conformal_nav::Body> bodies;     // static bodies
    std::shared_ptr<conformal_nav::PanelSystem> system;
    // warm start
    std::vector<cd> centroid;                    // holes of the last plan
    std::vector<double> gamma;
    std::vector<cd> path;
  };

  conformal_nav::Grid staticGrid(const nav2_costmap_2d::Costmap2D & master, const conformal_nav::Grid & g);
  std::vector<conformal_nav::Candidate> planLive(
    const nav2_costmap_2d::Costmap2D & cm, cd A, cd B, double yaw, int sx, int sy, int gx, int gy);

  std::string name_, global_frame_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  rclcpp::Logger logger_{rclcpp::get_logger("ConformalNavPlanner")};
  rclcpp::Clock::SharedPtr clock_;
  conformal_nav::PlannerParams params_;
  GridOptions grid_opt_;
  double window_margin_ = 3.0;
  bool live_ = true, use_static_layer_ = true, use_heading_ = true;
  Live cache_;
  LiveStats stats_;

  // speed profile -> Nav2 SpeedFilter mask; map importance for SLAM
  void publishFocus(const nav2_costmap_2d::Costmap2D & cm, const std::vector<cd> & path);
  double mask_width_ = 0.3, focus_margin_ = 2.0;
  bool publish_mask_ = true, publish_importance_ = true;
  conformal_nav::SpeedProfile profile_;
  rclcpp_lifecycle::LifecyclePublisher<nav_msgs::msg::OccupancyGrid>::SharedPtr mask_pub_, imp_pub_;
  rclcpp_lifecycle::LifecyclePublisher<nav2_msgs::msg::CostmapFilterInfo>::SharedPtr info_pub_;
};

}  // namespace conformal_nav_planner
