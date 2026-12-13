#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include "conformal_nav_planner/conformal_nav_planner.hpp"
#include "nav2_core/planner_exceptions.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "pluginlib/class_loader.hpp"

namespace
{
geometry_msgs::msg::PoseStamped pose(double x, double y)
{
  geometry_msgs::msg::PoseStamped p;
  p.header.frame_id = "map";
  p.pose.position.x = x;
  p.pose.position.y = y;
  p.pose.orientation.w = 1.0;
  return p;
}

struct Fixture : public ::testing::Test
{
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("planner_test");
    costmap = std::make_shared<nav2_costmap_2d::Costmap2DROS>("global_costmap");
    costmap->on_configure(rclcpp_lifecycle::State());
    auto * cm = costmap->getCostmap();
    // 8 x 4 m room, disk at (4, 2) r 0.6 (lethal) with an inscribed ring
    cm->resizeMap(160, 80, 0.05, 0.0, 0.0);
    for (unsigned i = 0; i < 80; ++i) {
      for (unsigned j = 0; j < 160; ++j) {
        double x = 0.05 * (j + 0.5), y = 0.05 * (i + 0.5);
        double r = std::hypot(x - 4.0, y - 2.0);
        unsigned char v = nav2_costmap_2d::FREE_SPACE;
        if (i < 2 || j < 2 || i >= 78 || j >= 158 || r < 0.5) {
          v = nav2_costmap_2d::LETHAL_OBSTACLE;
        } else if (r < 0.6) {
          v = nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
        } else if (r < 0.9) {
          v = 100;
        }
        cm->setCost(j, i, v);
      }
    }
  }

  rclcpp_lifecycle::LifecycleNode::SharedPtr node;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap;
};
}  // namespace

TEST_F(Fixture, LoadsThroughPluginlibAndPlans)
{
  pluginlib::ClassLoader<nav2_core::GlobalPlanner> loader("nav2_core", "nav2_core::GlobalPlanner");
  auto planner = loader.createSharedInstance("conformal_nav_planner::ConformalNavPlanner");
  planner->configure(node, "GridBased", nullptr, costmap);
  planner->activate();
  auto path = planner->createPlan(pose(0.5, 2.0), pose(7.5, 2.0), [] {return false;});
  ASSERT_GT(path.poses.size(), 10u);
  EXPECT_EQ(path.header.frame_id, costmap->getGlobalFrameID());
  auto * cm = costmap->getCostmap();
  for (const auto & p : path.poses) {
    unsigned mx, my;
    ASSERT_TRUE(cm->worldToMap(p.pose.position.x, p.pose.position.y, mx, my));
    EXPECT_LT(cm->getCost(mx, my), nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  }
  const auto & last = path.poses.back().pose.position;
  EXPECT_NEAR(last.x, 7.5, 1e-6);
  EXPECT_NEAR(last.y, 2.0, 1e-6);
  planner->deactivate();
  planner->cleanup();
}

TEST_F(Fixture, Exceptions)
{
  conformal_nav_planner::ConformalNavPlanner planner;
  planner.configure(node, "GridBased", nullptr, costmap);
  EXPECT_THROW(planner.createPlan(pose(4.0, 2.0), pose(7.5, 2.0), nullptr), nav2_core::StartOccupied);
  EXPECT_THROW(planner.createPlan(pose(0.5, 2.0), pose(4.0, 2.0), nullptr), nav2_core::GoalOccupied);
  EXPECT_THROW(planner.createPlan(pose(0.5, 2.0), pose(20.0, 2.0), nullptr),
    nav2_core::GoalOutsideMapBounds);
  EXPECT_THROW(planner.createPlan(pose(0.5, 2.0), pose(7.5, 2.0), [] {return true;}),
    nav2_core::PlannerCancelled);
}

TEST_F(Fixture, SmallWindowStillPlans)
{
  node->declare_parameter("GridBased.window_margin", 0.3);
  conformal_nav_planner::ConformalNavPlanner planner;
  planner.configure(node, "GridBased", nullptr, costmap);
  auto path = planner.createPlan(pose(3.0, 2.0), pose(5.0, 2.0), nullptr);
  EXPECT_GT(path.poses.size(), 5u);
}
