
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import ExecuteProcess, RegisterEventHandler, LogInfo
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.conditions import IfCondition

def generate_launch_description():
    interpolation_node = Node(
        package='arx_x5_controller',
        executable='robot_cmd_interpolation_node',
        name='robot_cmd_interpolation_node',
        output='screen',
        emulate_tty=True
    )

    arm_control_node = ExecuteProcess(
        cmd=['ros2', 'run', 'visual_grasp', 'arm_control_node'],
        name='arm_control_node_process',
        output='screen',
        emulate_tty=True,
        shell=True
    )

    interpolation_started_log = LogInfo(msg="Starting robot_cmd_interpolation_node...")
    arm_control_started_log = LogInfo(msg="robot_cmd_interpolation_node started successfully. Now starting arm_control_node in new terminal...")

    start_arm_control_handler = RegisterEventHandler(
        OnProcessStart(
            target_action=interpolation_node,
            on_start=[arm_control_started_log, arm_control_node]
        )
    )

    return LaunchDescription([
        interpolation_started_log,
        interpolation_node,
        start_arm_control_handler
    ])
