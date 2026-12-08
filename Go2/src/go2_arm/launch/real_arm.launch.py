"""抓取链路一键启动（真机，ROS2 Foxy）。

按官方的启动顺序拉起，每一步都等前一步的话题出现再起下一步：
    方舟 X5Controller → robot_cmd_interpolation_node（限速）→ visual_grasp arm_control_node + go2_grasp（执行器）
    → RealSense 相机（开深度对齐）→ go2_grasp_node（视觉）

前提：CAN 已启动（官方 ARX_X5/00-sh/ROS2/04single_arm.sh）。
go2_brain 要在终端里输入指令，单独开一个终端运行：ros2 run go2_brain go2_brain.py
退出本 launch 时，官方插值节点会让机械臂进入重力补偿（mode=3）。

用法：
    ros2 launch go2_arm real_arm.launch.py
    ros2 launch go2_arm real_arm.launch.py start_arm:=false     # 臂链路已经在跑，只起相机和视觉
    ros2 launch go2_arm real_arm.launch.py start_camera:=false  # 相机已经在跑
"""
import shlex
import sys
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

GO_ARM_DIR = Path(__file__).resolve().parent.parent   # 源码树里的包目录（需要 --symlink-install）
PYTHON = sys.executable
WAIT = GO_ARM_DIR / "scripts" / "wait_ros.py"


def pkg_exe(package, name):
    """直接指向安装好的可执行文件。不用 ros2 run：它只转发 Ctrl-C，节点被 SIGTERM 结束时会留下孤儿进程。"""
    return str(Path(get_package_prefix(package)) / "lib" / package / name)


def wait_then(topic, timeout, cmd, name, condition=None):
    """等话题出现后再执行 cmd。"""
    shell = "%s %s %s %s && exec %s" % (
        shlex.quote(PYTHON), shlex.quote(str(WAIT)), shlex.quote(topic), timeout,
        " ".join(shlex.quote(str(part)) for part in cmd))
    return ExecuteProcess(name=name, cmd=["bash", "-c", shell], output="screen", condition=condition)


def ros_array_param(name, value):
    """数组参数的命令行写法：name:=[v1,v2,...]（一律当浮点数，避免被解析成整数数组）。"""
    return "%s:=[%s]" % (name, ",".join(repr(float(v)) for v in value))


def executor_params(cfg):
    """go2_grasp 的参数来自 config/go_arm.yaml。"""
    arm, grasp = cfg["arm"], cfg["grasp"]
    home = cfg["pick_and_place_node"]["home_pose"]
    stow = cfg["pick_and_place_node"].get("stow_pose") or []
    for label, value in (("home_pose", home), ("stow_pose", stow)):
        if len(value) not in (0, 6):
            raise RuntimeError("pick_and_place_node.%s 要么留空，要么是 6 个数 [x,y,z,roll,pitch,yaw]" % label)
    if len(home) != 6:
        raise RuntimeError("pick_and_place_node.home_pose 必须是 6 个数（config/go_arm.yaml）")

    params = [
        "--ros-args",
        "-p", ros_array_param("home_pose", home),
        "-p", ros_array_param("gripper_max_width", [arm["gripper_max_width"]]),
        "-p", ros_array_param("gripper_open_cmd", [arm["gripper_open_cmd"]]),
        "-p", ros_array_param("gripper_close_cmd", [arm["gripper_close_cmd"]]),
        "-p", ros_array_param("gripper_close_width", [grasp["gripper_close_width"]]),
    ]
    if stow:
        params += ["-p", ros_array_param("stow_pose", stow)]
    return params


def generate_launch_description():
    start_arm = IfCondition(LaunchConfiguration("start_arm"))
    start_camera = IfCondition(LaunchConfiguration("start_camera"))

    cfg = yaml.safe_load((GO_ARM_DIR / "config" / "go_arm.yaml").read_text(encoding="utf-8"))

    return LaunchDescription([
        DeclareLaunchArgument("start_arm", default_value="true",
                              description="是否拉起机械臂控制链路（X5Controller、插值节点、visual_grasp、go2_grasp）"),
        DeclareLaunchArgument("start_camera", default_value="true", description="是否拉起 RealSense 相机"),
        LogInfo(msg=[
            "抓取链路启动中。另开一个终端运行 go2_brain 输入指令：ros2 run go2_brain go2_brain.py"
        ]),

        # ---- 机械臂：官方链路 + 我们的执行器 ----
        ExecuteProcess(
            name="x5_controller",
            cmd=["ros2", "launch", "arx_x5_controller", "open_single_arm.launch.py"],
            output="screen", condition=start_arm),
        wait_then("/arm_status", 60,
                  [pkg_exe("arx_x5_controller", "robot_cmd_interpolation_node")],
                  "robot_cmd_interpolation_node", condition=start_arm),
        wait_then("/end_effector/pose", 60,
                  [pkg_exe("visual_grasp", "arm_control_node")],
                  "arm_control_node", condition=start_arm),
        # go2_grasp 紧跟 visual_grasp 起：它一拿到反馈就钉住当前位姿，盖掉 visual_grasp 启动时发的原点目标
        wait_then("/end_effector/pose", 60,
                  [pkg_exe("go2_arm", "go2_grasp")] + executor_params(cfg),
                  "go2_grasp", condition=start_arm),

        # ---- 相机：驱动 4.51.1 的 aligned/pointcloud 输出在本机不可靠（aligned 图 848x480 但
        # camera_info 声称 1280x720；点云管线静默不出数据），点云由节点自对齐：
        # 原始深度+深度内参+TF 外参(depth→color)，见 save_pointcloud.py / go2_grasp_node ----
        ExecuteProcess(
            name="realsense",
            cmd=["ros2", "launch", "realsense2_camera", "rs_launch.py", "align_depth.enable:=true"],
            output="screen", condition=start_camera),
        wait_then("/camera/color/camera_info", 120,
                  [PYTHON, GO_ARM_DIR / "scripts" / "go2_grasp_node.py"], "go2_grasp_node"),
    ])
