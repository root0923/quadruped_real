cmake_minimum_required(VERSION 3.8)
project(go2_arm)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(arx5_arm_msg REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# BBoxDetect.srv：九格检测服务（服务端在 go2_brain，客户端在 go2_grasp_node / drag_teach_node / grasp_debug_node）
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/BBoxDetect.srv"
  DEPENDENCIES sensor_msgs
)

# 抓取执行器：Approach → Descent → 闭爪 → 回位。指令走官方 /arm/target_pose、/arm/target_gripper
add_executable(go2_grasp src/go2_grasp.cpp)
ament_target_dependencies(go2_grasp rclcpp std_msgs std_srvs arx5_arm_msg)

install(TARGETS go2_grasp DESTINATION lib/${PROJECT_NAME})

install(PROGRAMS
  scripts/go2_grasp_node.py
  scripts/drag_teach_node.py
  scripts/grasp_debug_node.py
  scripts/gripper_control.py
  scripts/save_pointcloud.py
  scripts/commissioning_check.py
  scripts/wait_ros.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

ament_package()
