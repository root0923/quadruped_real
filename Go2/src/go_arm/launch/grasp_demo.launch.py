
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
import os

def generate_launch_description():
    yolo_model_path_arg = DeclareLaunchArgument(
        'yolo_model_path',
        default_value='/home/unitree/mut/yolov8/weight/best.onnx',
        description='Path to YOLO ONNX model file'
    )

    enable_yolo_arg = DeclareLaunchArgument(
        'enable_yolo',
        default_value='true',
        description='Enable YOLO object detection'
    )

    auto_grasp_arg = DeclareLaunchArgument(
        'auto_grasp',
        default_value='true',
        description='Enable automatic grasping when objects are detected'
    )

    yolo_detection_node = Node(
        package='go_arm',
        executable='go2_yolov8',
        name='yolo_detection_node',
        output='screen',
        parameters=[{
            'enable_yolo': LaunchConfiguration('enable_yolo'),
            'yolo_model_path': LaunchConfiguration('yolo_model_path')
        }],
        remappings=[
            ('/camera/wrist/image_raw', '/camera/color/image_raw'),
            ('/camera/wrist/info', '/camera/color/camera_info')
        ]
    )

    pick_and_place_node = Node(
        package='go_arm',
        executable='go2_grasp',
        name='pick_and_place_node',
        output='screen',
        parameters=[{
            'auto_grasp_enabled': LaunchConfiguration('auto_grasp')
        }]
    )

    return LaunchDescription([
        yolo_model_path_arg,
        enable_yolo_arg,
        auto_grasp_arg,
        yolo_detection_node,
        pick_and_place_node
    ])
