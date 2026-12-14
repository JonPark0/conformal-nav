cmake_minimum_required(VERSION 3.16)
project(conformal_nav_planner LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_core REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(nav2_util REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

# ROS-free core (polygons, panel field, streamline tracer, planner)
add_library(conformal_nav_core STATIC src/core.cpp src/shorten.cpp src/speed.cpp)
set_target_properties(conformal_nav_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(conformal_nav_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(conformal_nav_core PUBLIC Eigen3::Eigen)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(conformal_nav_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Nav2 plugin
add_library(${PROJECT_NAME} SHARED src/conformal_nav_planner.cpp)
target_link_libraries(${PROJECT_NAME} PUBLIC conformal_nav_core)
ament_target_dependencies(${PROJECT_NAME} PUBLIC
  geometry_msgs nav2_core nav2_costmap_2d nav2_msgs nav2_util nav_msgs pluginlib rclcpp rclcpp_lifecycle)

pluginlib_export_plugin_description_file(nav2_core conformal_nav_planner.xml)

# Command-line tool: plan on a PGM map (used to cross-check with Python)
add_executable(conformal_nav_cli src/cli.cpp)
target_link_libraries(conformal_nav_cli conformal_nav_core)

install(TARGETS conformal_nav_core ${PROJECT_NAME} conformal_nav_cli
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(FILES conformal_nav_planner.xml DESTINATION share/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_core test/test_core.cpp)
  target_link_libraries(test_core conformal_nav_core)
  # pluginlib looks plugins up in the ament index: this install space plus the
  # ROS prefixes seen at configure time (the test env may not be sourced, e.g. in CI)
  # ROS logs into the build tree (CI runners may have no writable HOME)
  string(REPLACE ";" ":" _ament_prefixes "$ENV{AMENT_PREFIX_PATH}")
  ament_add_gtest(test_plugin test/test_plugin.cpp
    APPEND_ENV AMENT_PREFIX_PATH=${CMAKE_INSTALL_PREFIX}:${_ament_prefixes}
    ENV ROS_LOG_DIR=${CMAKE_CURRENT_BINARY_DIR}/ros_log)
  target_link_libraries(test_plugin ${PROJECT_NAME})
endif()

ament_export_include_directories(include/${PROJECT_NAME})
ament_export_libraries(${PROJECT_NAME})
ament_export_targets(export_${PROJECT_NAME})
ament_export_dependencies(Eigen3 geometry_msgs nav2_core nav2_costmap_2d nav2_msgs nav2_util nav_msgs
  pluginlib rclcpp rclcpp_lifecycle)
ament_package()
