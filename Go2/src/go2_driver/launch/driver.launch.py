from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from launch.conditions import IfCondition

import os

def generate_launch_description():

    go2_descrition_pkg = get_package_share_directory("go2_description")
    go2_driver_pkg = get_package_share_directory("go2_driver")
    go2_lidar_pkg = get_package_share_directory("livox_ros_driver2")

    use_rviz = DeclareLaunchArgument(
        name="use_rviz",
        default_value="true",
    )

    # point_to_scan 的水平视场角(度), 即 /scan 覆盖的范围:
    #   360 -> 整圈, angle_min/angle_max = ∓π      (默认, 与之前行为一致)
    #   180 -> 只保留前方 ±90°, /scan 只有 180 条读数
    # 用法: ros2 launch go2_driver driver.launch.py scan_fov:=180
    # 注意: 改这个不需要重新 colcon build, launch 文件是 symlink-install 的。
    scan_fov = DeclareLaunchArgument(
        name="scan_fov",
        default_value="180",
        description="point_to_scan 视场角(度): 180=前方±90°(默认), 360=整圈",
    )

    # 度 -> 弧度的一半, 0.5*π/180
    HALF_DEG = "0.008726646259971648"

    return LaunchDescription([
        use_rviz,
        scan_fov,
        IncludeLaunchDescription(
            launch_description_source=PythonLaunchDescriptionSource(
                launch_file_path=os.path.join(go2_descrition_pkg,"launch","display.launch.py")
            ),
            launch_arguments=[("use_joint_state_publisher","false")]
        ),
        Node(
            package="go2_driver",
            executable="driver",
            output="screen",
            parameters=[os.path.join(go2_driver_pkg,"params","driver.yaml")]
        ),
	Node(
	    package="tf2_ros",
	    executable="static_transform_publisher",
	    arguments=["0.17", "0", "0.08", "0", "0", "0", "base", "livox_frame"]
	),
        Node(
            package="go2_twist_bridge",
            executable="twist_bridge"
        ),
        Node(
            package="go2_nav",
            executable="point_to_scan",
            parameters=[{
                "angle_min": PythonExpression(
                    ["-", LaunchConfiguration("scan_fov"), "* ", HALF_DEG]),
                "angle_max": PythonExpression(
                    [LaunchConfiguration("scan_fov"), "* ", HALF_DEG]),
            }],
        ),
        Node(
        package="go2_driver",
        executable="lidar_filter"
    )
    ])
