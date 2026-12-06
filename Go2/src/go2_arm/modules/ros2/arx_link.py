"""与方舟 X5 机械臂通信的统一入口。所有位姿都在方舟自报坐标系下（见 poses.py），这里不做坐标换算。

两种指令后端（ROS 参数 arm_backend，或构造时传 backend=）：

  official（默认）—— 走官方链路，指令经 visual_grasp → robot_cmd_interpolation_node（限速）→ X5Controller：
      /arm/target_pose    std_msgs/Float32MultiArray [x, y, z, roll, pitch, yaw]  ← 本模块发布
      /arm/target_gripper std_msgs/Float32（0~5 刻度）                            ← 本模块发布
    可以发末端位姿和夹爪；不能切模式。

  direct —— 直接发 RobotCmd 到 arm_cmd，只连 X5Controller 时用（示教、上电核对）：
      arm_cmd  arx5_arm_msg/RobotCmd ← 本模块发布
    可以切模式（重力补偿 mode=3、位置保持 mode=5、回零 mode=1）。官方 visual_grasp 会不停地发
    mode=4，所以用这个后端时不能同时开它。

反馈统一来自 /arm_status（X5Controller 100Hz 发布），话题名可用参数 arm_status_topic 改。
"""
import time

import numpy as np
from arx5_arm_msg.msg import RobotCmd, RobotStatus
from std_msgs.msg import Float32, Float32MultiArray

from modules.ros2 import poses

MODE_GO_HOME = 1
MODE_GRAVITY_COMP = 3
MODE_END_CONTROL = 4
MODE_POSITION_CONTROL = 5

BACKEND_OFFICIAL = "official"
BACKEND_DIRECT = "direct"

DEFAULT_CMD_TOPIC = "/arm_cmd"
DEFAULT_STATUS_TOPIC = "/arm_status"
DEFAULT_TARGET_POSE_TOPIC = "/arm/target_pose"
DEFAULT_GRIPPER_TOPIC = "/arm/target_gripper"


class ArxLink:
    """挂在任意 rclpy Node 上使用：ArxLink(node)。"""

    def __init__(self, node, gripper_max_width=0.06, gripper_open_cmd=5.0, gripper_close_cmd=1.4,
                 backend=BACKEND_OFFICIAL, cmd_topic=None, status_topic=None,
                 target_pose_topic=None, gripper_topic=None, callback_group=None):
        self._node = node
        self._latest = None
        self._gripper_cmd = float(gripper_open_cmd)
        self._max_width = float(gripper_max_width)
        self._open_cmd = float(gripper_open_cmd)
        self._close_cmd = float(gripper_close_cmd)

        backend = node.declare_parameter("arm_backend", backend).value
        if backend not in (BACKEND_OFFICIAL, BACKEND_DIRECT):
            raise ValueError("arm_backend 只能是 official 或 direct，当前 %r" % backend)
        self._backend = backend
        self._cmd_pub = None
        if backend == BACKEND_DIRECT:
            cmd_topic = cmd_topic or node.declare_parameter("arm_cmd_topic", DEFAULT_CMD_TOPIC).value
            self._cmd_pub = node.create_publisher(RobotCmd, cmd_topic, 10)

        status_topic = status_topic or node.declare_parameter("arm_status_topic", DEFAULT_STATUS_TOPIC).value
        target_pose_topic = (target_pose_topic or node.declare_parameter(
            "arm_target_pose_topic", DEFAULT_TARGET_POSE_TOPIC).value)
        gripper_topic = gripper_topic or node.declare_parameter("arm_gripper_topic", DEFAULT_GRIPPER_TOPIC).value
        self._pose_pub = node.create_publisher(Float32MultiArray, target_pose_topic, 10)
        self._grip_pub = node.create_publisher(Float32, gripper_topic, 10)
        node.create_subscription(RobotStatus, status_topic, self._on_status, 10,
                                 callback_group=callback_group)

    @property
    def backend(self):
        return self._backend

    def _on_status(self, msg):
        self._latest = msg

    # ---------- 反馈 ----------

    def status(self, timeout=5.0):
        """最新一帧控制器反馈；一直收不到就报错（控制器没起来）。"""
        deadline = time.monotonic() + timeout
        while self._latest is None:
            if time.monotonic() > deadline:
                raise RuntimeError("没有收到 /arm_status（方舟控制器未运行？话题名见 arm_status_topic 参数）")
            time.sleep(0.02)
        return self._latest

    def pose(self, timeout=5.0):
        """法兰当前位姿，方舟坐标系下的 4×4 矩阵。"""
        return poses.xyzrpy_to_matrix(self.status(timeout).end_pos)

    # ---------- 夹爪 ----------

    def gripper_cmd_for_width(self, width):
        """开口宽度（米）线性换算成方舟夹爪指令。"""
        ratio = min(max(float(width) / self._max_width, 0.0), 1.0)
        return self._close_cmd + (self._open_cmd - self._close_cmd) * ratio

    def set_gripper_width(self, width):
        """设置夹爪开口宽度（米）。official 后端立即下发；direct 后端随下一条 arm_cmd 带出去。"""
        self._gripper_cmd = self.gripper_cmd_for_width(width)
        if self._backend == BACKEND_OFFICIAL:
            self._grip_pub.publish(Float32(data=float(self._gripper_cmd)))

    def set_gripper_cmd(self, scale):
        """直接下发方舟夹爪刻度（0~5：全闭=0，官方抓握闭合=1.4，张开=5.0）。下发语义同 set_gripper_width。"""
        self._gripper_cmd = float(scale)
        if self._backend == BACKEND_OFFICIAL:
            self._grip_pub.publish(Float32(data=float(self._gripper_cmd)))

    # ---------- 指令 ----------

    def move_to(self, T):
        """让法兰运动到 T（方舟内置 IK；official 后端由插值节点限速）。"""
        if self._backend == BACKEND_OFFICIAL:
            xyzrpy = poses.matrix_to_xyzrpy(T)
            self._pose_pub.publish(Float32MultiArray(data=[float(v) for v in xyzrpy]))
            return
        self.send(MODE_END_CONTROL, T)

    def send(self, mode, T=None):
        """direct 后端：发一条 arm_cmd。

        T 给出时按末端位姿下发（mode=4 由方舟自己做 IK）；否则沿用控制器最近反馈的
        末端位姿和关节角，适合只切模式或只改夹爪。
        """
        if self._backend != BACKEND_DIRECT:
            raise RuntimeError("切模式只能用 direct 后端（arm_backend:=direct），且不能同时开官方 visual_grasp")
        latest = self._latest
        if T is not None:
            end_pos = [float(v) for v in poses.matrix_to_xyzrpy(T)]
        elif latest is not None:
            end_pos = [float(v) for v in latest.end_pos]
        else:
            end_pos = [0.0] * 6
        joint_pos = ([float(v) for v in latest.joint_pos[:6]] if latest is not None else [0.0] * 6)

        cmd = RobotCmd()
        cmd.header.stamp = self._node.get_clock().now().to_msg()
        cmd.end_pos = end_pos
        cmd.joint_pos = joint_pos
        cmd.mode = int(mode)
        cmd.gripper = self._gripper_cmd
        self._cmd_pub.publish(cmd)

    def gravity_compensation(self):
        """重力补偿：臂可以被人手拖动。"""
        self.send(MODE_GRAVITY_COMP)

    def hold(self):
        """退出拖动：按当前关节角原地保持。"""
        self.send(MODE_POSITION_CONTROL)

    def go_home(self):
        """回到方舟控制器里配置的回零位（go_home_position 参数）。"""
        self.send(MODE_GO_HOME)

    def wait_until(self, T_target, tol=0.02, timeout=12.0, resend_period=0.5, resend=False):
        """等法兰位置进入目标 tol 范围（只比位置，和 go2_grasp 的判据一致）。"""
        target = np.asarray(T_target, dtype=np.float64)[:3, 3]
        start = time.monotonic()
        last_sent = 0.0
        while True:
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                return False
            T = self.pose(timeout=min(remaining, 1.0) if self._latest is not None else remaining)
            if float(np.linalg.norm(T[:3, 3] - target)) <= tol:
                return True
            if resend and time.monotonic() - last_sent >= resend_period:
                self.move_to(T_target)
                last_sent = time.monotonic()
            time.sleep(0.05)
