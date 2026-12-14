#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>

#include "conformal_nav_planner/conformal_nav_planner.hpp"
#include "nav2_core/planner_exceptions.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/static_layer.hpp"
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

namespace
{
// static layer: walls + disk at (4, 2); master: static + a person disk at p,
// both inflated by the layered costmap's inscribed radius
void paint(nav2_costmap_2d::Costmap2DROS & ros, std::complex<double> person, bool fill_static)
{
  auto * layered = ros.getLayeredCostmap();
  std::shared_ptr<nav2_costmap_2d::StaticLayer> sl;
  for (auto & l : *layered->getPlugins()) {
    if ((sl = std::dynamic_pointer_cast<nav2_costmap_2d::StaticLayer>(l))) {break;}
  }
  ASSERT_TRUE(sl);
  auto * cm = ros.getCostmap();
  const double r = layered->getInscribedRadius(), res = 0.05;
  auto lethal_static = [](double x, double y, unsigned i, unsigned j) {
      return i < 2 || j < 2 || i >= 78 || j >= 158 || std::hypot(x - 4.0, y - 2.0) < 0.5;
    };
  if (fill_static) {
    sl->matchSize();
    for (unsigned i = 0; i < 80; ++i) {
      for (unsigned j = 0; j < 160; ++j) {
        double x = res * (j + 0.5), y = res * (i + 0.5);
        sl->setCost(j, i, lethal_static(x, y, i, j) ? nav2_costmap_2d::LETHAL_OBSTACLE :
          nav2_costmap_2d::FREE_SPACE);
      }
    }
  }
  const int R = static_cast<int>(std::floor(r / res + 1e-9));
  std::vector<unsigned char> m(160 * 80, nav2_costmap_2d::FREE_SPACE);
  for (int i = 0; i < 80; ++i) {
    for (int j = 0; j < 160; ++j) {
      double x = res * (j + 0.5), y = res * (i + 0.5);
      bool leth = lethal_static(x, y, i, j) || std::abs(std::complex<double>(x, y) - person) < 0.25;
      if (!leth) {continue;}
      for (int di = -R; di <= R; ++di) {
        for (int dj = -R; dj <= R; ++dj) {
          int a = i + di, b = j + dj;
          if (a < 0 || b < 0 || a >= 80 || b >= 160 || (di * di + dj * dj) * res * res > r * r + 1e-12) {continue;}
          if (m[a * 160 + b] != nav2_costmap_2d::LETHAL_OBSTACLE) {m[a * 160 + b] = nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;}
        }
      }
      m[i * 160 + j] = nav2_costmap_2d::LETHAL_OBSTACLE;
    }
  }
  for (int i = 0; i < 80; ++i) {
    for (int j = 0; j < 160; ++j) {cm->setCost(j, i, m[i * 160 + j]);}
  }
}

void expect_free(nav2_costmap_2d::Costmap2D * cm, const nav_msgs::msg::Path & path)
{
  for (const auto & p : path.poses) {
    unsigned mx, my;
    ASSERT_TRUE(cm->worldToMap(p.pose.position.x, p.pose.position.y, mx, my));
    EXPECT_LT(cm->getCost(mx, my), nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  }
}
}  // namespace

TEST_F(Fixture, LiveReusesFactorisationAndWarmStarts)
{
  conformal_nav_planner::ConformalNavPlanner planner;
  planner.configure(node, "GridBased", nullptr, costmap);
  auto p1 = planner.createPlan(pose(0.5, 2.0), pose(7.5, 2.0), nullptr);
  EXPECT_TRUE(planner.lastStats().live);
  EXPECT_FALSE(planner.lastStats().static_reused);
  auto p2 = planner.createPlan(pose(0.8, 2.0), pose(7.5, 2.0), nullptr);   // same costmap
  EXPECT_TRUE(planner.lastStats().static_reused);
  EXPECT_TRUE(planner.lastStats().warm);
  expect_free(costmap->getCostmap(), p2);
}

TEST_F(Fixture, LiveMovingObstacleByBlockUpdate)
{
  paint(*costmap, {2.5, 2.6}, true);
  conformal_nav_planner::ConformalNavPlanner planner;
  planner.configure(node, "GridBased", nullptr, costmap);
  auto p1 = planner.createPlan(pose(0.5, 2.0), pose(7.5, 2.0), nullptr);
  ASSERT_TRUE(planner.lastStats().live);
  EXPECT_EQ(planner.lastStats().n_dynamic, 1);
  expect_free(costmap->getCostmap(), p1);
  node->declare_parameter("Cold.live", false);
  conformal_nav_planner::ConformalNavPlanner cold;
  cold.configure(node, "Cold", nullptr, costmap);
  double t_live = 0, t_cold = 0;
  for (double y : {2.4, 2.2, 2.0, 1.8}) {                  // the person walks down
    paint(*costmap, {2.5, y}, false);
    auto t0 = std::chrono::steady_clock::now();
    cold.createPlan(pose(0.6, 2.0), pose(7.5, 2.0), nullptr);
    auto t1 = std::chrono::steady_clock::now();
    auto p = planner.createPlan(pose(0.6, 2.0), pose(7.5, 2.0), nullptr);
    auto t2 = std::chrono::steady_clock::now();
    t_cold += std::chrono::duration<double, std::milli>(t1 - t0).count() / 4;
    t_live += std::chrono::duration<double, std::milli>(t2 - t1).count() / 4;
    EXPECT_TRUE(planner.lastStats().live);
    EXPECT_TRUE(planner.lastStats().static_reused);
    EXPECT_EQ(planner.lastStats().n_dynamic, 1);
    expect_free(costmap->getCostmap(), p);
  }
  std::cout << "[timing] mean replan: live " << t_live << " ms, cold " << t_cold << " ms\n";
}

TEST_F(Fixture, SpeedMaskAndImportance)
{
  node->declare_parameter("Speed.speed.enabled", true);
  conformal_nav_planner::ConformalNavPlanner planner;
  planner.configure(node, "Speed", nullptr, costmap);
  node->configure();
  node->activate();
  planner.activate();
  auto sub_node = std::make_shared<rclcpp::Node>("focus_listener");
  nav_msgs::msg::OccupancyGrid::SharedPtr mask, imp;
  nav2_msgs::msg::CostmapFilterInfo::SharedPtr info;
  auto qos = rclcpp::QoS(1).transient_local().reliable();
  auto s1 = sub_node->create_subscription<nav_msgs::msg::OccupancyGrid>(
    "Speed/speed_mask", qos, [&](nav_msgs::msg::OccupancyGrid::SharedPtr m) {mask = m;});
  auto s2 = sub_node->create_subscription<nav_msgs::msg::OccupancyGrid>(
    "Speed/importance", qos, [&](nav_msgs::msg::OccupancyGrid::SharedPtr m) {imp = m;});
  auto s3 = sub_node->create_subscription<nav2_msgs::msg::CostmapFilterInfo>(
    "Speed/speed_filter_info", qos, [&](nav2_msgs::msg::CostmapFilterInfo::SharedPtr m) {info = m;});
  auto path = planner.createPlan(pose(0.5, 2.0), pose(7.5, 2.0), nullptr);
  ASSERT_GT(path.poses.size(), 10u);
  const auto & pr = planner.lastProfile();
  ASSERT_FALSE(pr.v.empty());
  EXPECT_GT(pr.time(), 7.0);               // 7 m at <= 1 m/s
  rclcpp::executors::SingleThreadedExecutor ex;
  ex.add_node(sub_node);
  auto t0 = std::chrono::steady_clock::now();
  while ((!mask || !imp || !info) && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
    ex.spin_some(std::chrono::milliseconds(50));
  }
  ASSERT_TRUE(mask && imp && info);
  EXPECT_EQ(info->type, 1);
  EXPECT_EQ(mask->info.width, costmap->getCostmap()->getSizeInCellsX());
  int lo = 101, n = 0;
  for (int8_t v : mask->data) {if (v > 0) {lo = std::min<int>(lo, v); ++n;}}
  EXPECT_GT(n, 100);
  EXPECT_LT(lo, 100);                      // slower than v_max somewhere (next to the disk)
  int imax = 0;
  for (int8_t v : imp->data) {imax = std::max<int>(imax, v);}
  EXPECT_GT(imax, 10);
  planner.deactivate();
}
