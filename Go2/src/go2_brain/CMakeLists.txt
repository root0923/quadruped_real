cmake_minimum_required(VERSION 3.8)
project(go2_brain)

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)

install(PROGRAMS
  scripts/go2_brain.py
  DESTINATION lib/${PROJECT_NAME})

ament_package()
