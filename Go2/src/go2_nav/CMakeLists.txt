cmake_minimum_required(VERSION 3.5)
project(go2_nav)

if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(unitree_api REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(slam_toolbox REQUIRED)
find_package(PCL 1.10 REQUIRED)
if(PCL_FOUND)
  add_definitions(${PCL_DEFINITIONS})
  include_directories(${PCL_INCLUDE_DIRS})
  link_directories(${PCL_LIBRARY_DIRS})
endif()

find_package(pcl_conversions REQUIRED)

add_executable(twist src/twist.cpp)
target_include_directories(twist PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

ament_target_dependencies(
  twist
  rclcpp
  geometry_msgs
  unitree_api
)

if(PCL_FOUND)
  target_link_libraries(twist ${PCL_LIBRARIES})
endif()

install(TARGETS twist
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch params
  DESTINATION share/${PROJECT_NAME}
)
add_executable(point_to_scan src/point_to_scan.cpp)
target_include_directories(point_to_scan PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

ament_target_dependencies(
  point_to_scan
  rclcpp
  sensor_msgs
  pcl_conversions
)
if(PCL_FOUND)
  target_link_libraries(point_to_scan ${PCL_LIBRARIES})
endif()

install(TARGETS point_to_scan
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
