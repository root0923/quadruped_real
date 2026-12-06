import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='arx_x5_controller',
            executable='robot_cmd_interpolation_node',
            name='robot_cmd_interpolation_node',
            output='screen'
        )
    ])
