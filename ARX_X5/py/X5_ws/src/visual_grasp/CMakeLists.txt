cmake_minimum_required(VERSION 3.8)
project(visual_grasp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(arx5_arm_msg REQUIRED)

add_executable(arm_control_node src/arm_control_interface.cpp src/arm_control_node.cpp)
target_include_directories(arm_control_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(arm_control_node PUBLIC c_std_99 cxx_std_17)
ament_target_dependencies(
  arm_control_node
  "rclcpp"
  "rclpy"
  "std_msgs"
  "arx5_arm_msg"
)

install(TARGETS arm_control_node
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
