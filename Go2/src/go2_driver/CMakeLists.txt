cmake_minimum_required(VERSION 3.8)
project(go2_driver)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(unitree_go REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(OpenMP REQUIRED)
find_package(tf2_eigen REQUIRED)

add_executable(driver src/driver.cpp)
add_executable(lidar_filter src/lidar_filter.cpp)
add_executable(lidar_localization src/lidar_localization.cpp)

target_include_directories(driver PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(driver PUBLIC c_std_99 cxx_std_17)

ament_target_dependencies(
  driver
  "rclcpp"
  "unitree_go"
  "sensor_msgs"
  "tf2"
  "tf2_ros"
  "geometry_msgs"
  "nav_msgs"
  "pcl_conversions"
  "pcl_ros"
)

install(TARGETS driver
  DESTINATION lib/${PROJECT_NAME})

ament_target_dependencies(
  lidar_filter
  "rclcpp"
  "unitree_go"
  "sensor_msgs"
  "tf2"
  "tf2_ros"
  "geometry_msgs"
  "nav_msgs"
  "pcl_conversions"
  "pcl_ros"
)
install(TARGETS lidar_filter
  DESTINATION lib/${PROJECT_NAME})
target_include_directories(lidar_localization PUBLIC
$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
$<INSTALL_INTERFACE:include>)
ament_target_dependencies(
  lidar_localization
  "rclcpp"
  "unitree_go"
  "sensor_msgs"
  "tf2"
  "tf2_ros"
  "geometry_msgs"
  "nav_msgs"
  "pcl_conversions"
  "pcl_ros"
  "tf2_geometry_msgs"
  "cv_bridge"
  "OpenCV"
  "std_srvs"
  "tf2_eigen"
)
target_include_directories(lidar_localization PRIVATE
  /opt/ros/foxy/include
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)
install(TARGETS lidar_localization
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz params
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
