cmake_minimum_required(VERSION 3.5)
project(go_arm)

if(NOT CMAKE_C_STANDARD)
  set(CMAKE_C_STANDARD 99)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

include_directories(${EIGEN3_INCLUDE_DIRS})

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Mycaryolo.msg"
  "msg/PhotosData.msg"
  DEPENDENCIES geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)

add_executable(go2_grasp src/go2_grasp.cpp)
target_include_directories(go2_grasp PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIR})
ament_target_dependencies(
  go2_grasp
  rclcpp
  geometry_msgs
  std_msgs
)

rosidl_target_interfaces(go2_grasp
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

install(TARGETS go2_grasp
  DESTINATION lib/${PROJECT_NAME})

add_executable(go2_yolov8 src/go2_yolov8.cpp)
target_include_directories(go2_yolov8 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIR})
ament_target_dependencies(
  go2_yolov8
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
  cv_bridge
)
target_link_libraries(go2_yolov8 ${OpenCV_LIBRARIES})

rosidl_target_interfaces(go2_yolov8
  ${PROJECT_NAME} "rosidl_typesupport_cpp"
)

install(TARGETS go2_yolov8
  DESTINATION lib/${PROJECT_NAME})

add_executable(go_command_interface src/go_command_interface.cpp)
target_include_directories(go_command_interface PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIR})
ament_target_dependencies(
  go_command_interface
  rclcpp
  rclcpp_action
  std_msgs
  geometry_msgs
  nav2_msgs
)

install(TARGETS go_command_interface
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
