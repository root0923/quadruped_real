#!/usr/bin/env python3
"""ROS2 假环境端到端验证（不接硬件）。

真进程：官方 robot_cmd_interpolation_node、go2_grasp（C++）、go2_grasp_node、drag_teach_node、grasp_debug_node。

前提：先 source 两个工作区的 install/setup.bash（ARX_X5/ROS2/X5_ws 和 Go2），用系统 python3 运行：
    python3 tests/ros2_dryrun_go_arm.py
默认在 ROS_DOMAIN_ID=42 里跑（可用环境变量改），免得和真机上正在跑的节点互相干扰。

本机 python 没有 open3d 时会在 import 前挂一个最小占位，并在调用层 mock 位姿估计输出和深度自对齐。重点实测：
  1. 真实 ROS2 通信：/arm_cmd_li（调试工具 → 官方插值节点）、/arm_cmd（插值节点 → X5Controller）、
     /arm/target_pose、/arm/target_gripper（官方链路入口）、/arm_status、
     RealSense 相机话题（彩色、原始深度 16UC1 毫米、彩色和深度两套内参）、/fm9g_bbox_detect、/go2_arm/go_home、
     /grasp_command、/arm_end_pose_quaternion、/pick_place_result、/grasp_result
  2. 真实官方插值节点：调试工具只发一条指令，它一小步一小步推进后以 100Hz 转发给 X5Controller；
     重力补偿 mode=3、位置保持 mode=5 原样透传
  3. 插值节点没起时，调试工具发指令直接报错，而不是空等到到位超时
  4. drag_teach_node（经插值节点）：回 Home → 拍照调检测 → 切 mode=3 → 手拖到位静止采样 → 写修正 → 切回 mode=5
  5. grasp_debug_node（经插值节点）：回 Home → 估计 → 走到 Approach/抓取点 → 回车闭合夹爪 → 回车回 Home
  6. 真实 C++ go2_grasp 进程：钉住当前位姿 → 回 Home → 收抓取目标 → Approach → Descent → 闭爪 → 回位 → 发成功；
     第二次抓取前先响应 go_home 回到 Home 再拍照
"""
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

# 和真机上正在跑的节点隔离开（必须在 import rclpy 之前设置）
os.environ.setdefault("ROS_DOMAIN_ID", "42")

import numpy as np
import yaml
from ament_index_python.packages import get_package_prefix

# 系统 python 未装 open3d 时挂最小占位，只满足模块顶层 import
if importlib.util.find_spec("open3d") is None:
    sys.modules["open3d"] = types.ModuleType("open3d")

ROOT = Path(__file__).resolve().parents[1]
GO_ARM_DIR = ROOT / "Go2/src/go2_arm"
sys.path.insert(0, str(GO_ARM_DIR))
sys.path.insert(0, str(GO_ARM_DIR / "scripts"))

import rclpy
from arx5_arm_msg.msg import RobotCmd, RobotStatus
from modules.ros2.cvbridge import CvBridge
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Float32, Float32MultiArray, String

from go2_arm.srv import BBoxDetect
from modules.ros2 import poses
from modules.ros2.arx_link import ArxLink, BACKEND_INTERPOLATED

START_XYZRPY = [0.0, 0.0, 0.10, 0.0, 0.0, 0.0]
HOME_XYZRPY = [0.15, 0.0, 0.25, 0.0, 0.4, 0.0]
STOW_XYZRPY = [0.0, 0.0, 0.10, 0.0, 0.0, 0.0]
PRED_TARGET = poses.xyzrpy_to_matrix([0.22, -0.05, 0.15, 0.1, 0.3, -0.2])
TAUGHT_POSE = poses.xyzrpy_to_matrix([0.20, -0.03, 0.14, 0.1, 0.3, -0.2])
GRIPPER_OPEN_CMD = 5.0     # 官方 2023 版：张开
GRIPPER_CLOSE_CMD = 1.4    # 官方 2023 版：闭合
# 官方插值节点每个控制周期（最长 50ms）末端最多前进的距离 / 转过的角度
LIMITER_MAX_STEP_M = 0.15 * 0.05
LIMITER_MAX_STEP_RAD = 0.6 * 0.05


class FakeAligner:
    """深度自对齐的替身：假相机的深度和彩色分辨率、内参相同，原始深度直接当对齐深度用。

    真 DepthSelfAligner 会开一个 TF 监听线程并单独 spin 整个节点，节点再被本测试的执行器 spin 一遍时，
    Humble 下那个线程会报 IndexError；外参对齐的几何本身由单测覆盖。
    """

    def __init__(self, node, log=None, tf_timeout=5.0):
        pass

    @staticmethod
    def align(depth_m, depth_k, color_k, color_hw):
        return depth_m.reshape(color_hw).copy()


class FakeArmChain(Node):
    """假的 X5Controller（吃 /arm_cmd）+ 假 visual_grasp 入口（吃 /arm/target_pose）+ 假 RealSense + 假 BBOX 服务。"""

    POS_STEP = 0.004     # 每 tick（20ms）最多走的米数
    ROT_STEP = 0.02      # 每 tick 最多转的弧度

    def __init__(self):
        super().__init__("fake_arm_chain")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.cur_end = np.array(START_XYZRPY, dtype=np.float64)
        self.target_end = self.cur_end.copy()
        self.mode = 5
        self.gripper = GRIPPER_OPEN_CMD
        # 官方链路入口收到的东西 / 插值节点转发给 X5Controller 的东西 / 调试工具直接交给插值节点的东西
        self.pose_log = []
        self.gripper_log = []
        self.cmd_log = []
        self.li_log = []
        self.bbox_calls = 0
        self.bbox_arm_pos = []

        self.status_pub = self.create_publisher(RobotStatus, "/arm_status", 10)
        self.create_subscription(Float32MultiArray, "/arm/target_pose", self._on_target_pose, 10)
        self.create_subscription(Float32, "/arm/target_gripper", self._on_target_gripper, 10)
        self.create_subscription(RobotCmd, "/arm_cmd", self._on_cmd, 10)

        self.rgb_pub = self.create_publisher(Image, "/camera/color/image_raw", 10)
        self.depth_pub = self.create_publisher(Image, "/camera/depth/image_rect_raw", 10)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/color/camera_info", 10)
        self.depth_info_pub = self.create_publisher(CameraInfo, "/camera/depth/camera_info", 10)
        self.create_service(BBoxDetect, "/fm9g_bbox_detect", self._on_bbox)

        self.create_timer(0.02, self._tick_arm)
        self.create_timer(0.10, self._tick_camera)

    def _on_target_pose(self, msg: Float32MultiArray):
        if len(msg.data) != 6:
            return
        with self.lock:
            self.target_end = np.array(msg.data, dtype=np.float64)
            self.pose_log.append(self.target_end.copy())

    def _on_target_gripper(self, msg: Float32):
        with self.lock:
            self.gripper = float(msg.data)
            self.gripper_log.append(self.gripper)

    def _on_cmd(self, msg: RobotCmd):
        with self.lock:
            self.mode = int(msg.mode)
            self.gripper = float(msg.gripper)
            if self.mode == 4:
                self.target_end = np.array(msg.end_pos, dtype=np.float64)
            self.cmd_log.append((self.mode, list(msg.end_pos), self.gripper))

    def start_cmd_li_log(self):
        """开始记录调试工具直接交给插值节点的指令。

        不能在构造时就订：那会让假环境自己成为 /arm_cmd_li 的订阅者，"没人接收就报错"就测不出来了。
        """
        self.create_subscription(RobotCmd, "/arm_cmd_li", self._on_cmd_li, 10)

    def _on_cmd_li(self, msg: RobotCmd):
        with self.lock:
            self.li_log.append((int(msg.mode), list(msg.end_pos), float(msg.gripper)))

    def set_dragged_pose(self, T):
        with self.lock:  # 人手把臂拖走：既不是指令也不是执行，直接改当前位置
            self.cur_end = poses.matrix_to_xyzrpy(T)
            self.target_end = self.cur_end.copy()

    def _tick_arm(self):
        with self.lock:
            diff = self.target_end - self.cur_end
            step = np.concatenate([np.clip(diff[:3], -self.POS_STEP, self.POS_STEP),
                                   np.clip(diff[3:], -self.ROT_STEP, self.ROT_STEP)])
            self.cur_end = self.cur_end + step
            msg = RobotStatus()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.end_pos = [float(v) for v in self.cur_end]
            msg.joint_pos = [0.0] * 7
            msg.joint_vel = [0.0] * 7
            msg.joint_cur = [0.0] * 7
        self.status_pub.publish(msg)

    def _tick_camera(self):
        # RealSense 的样子：彩色 bgr8，原始深度是 16UC1 毫米，彩色和深度各发一套内参
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        depth_mm = np.full((120, 160), 350, dtype=np.uint16)

        def camera_info():
            info = CameraInfo()
            info.width, info.height = 160, 120
            info.k = [200.0, 0.0, 80.0, 0.0, 200.0, 60.0, 0.0, 0.0, 1.0]
            return info

        self.rgb_pub.publish(self.bridge.cv2_to_imgmsg(rgb, encoding="bgr8"))
        self.depth_pub.publish(self.bridge.cv2_to_imgmsg(depth_mm, encoding="16UC1"))
        self.info_pub.publish(camera_info())
        self.depth_info_pub.publish(camera_info())

    def _on_bbox(self, req, res):
        with self.lock:
            self.bbox_calls += 1
            self.bbox_arm_pos.append(self.cur_end.copy())
        res.success = True
        res.error_message = ""
        res.bbox_xyxy = [40, 24, 120, 96]
        return res


def biggest_step(cmds):
    """连续两条都是 mode=4 的相邻指令之间，末端位置和姿态的最大跳变。"""
    pos, rot = 0.0, 0.0
    for (mode_a, a, _), (mode_b, b, _) in zip(cmds, cmds[1:]):
        if mode_a != 4 or mode_b != 4:
            continue
        pos = max(pos, float(np.linalg.norm(np.array(b[:3]) - np.array(a[:3]))))
        rot = max(rot, float(np.max(np.abs(np.array(b[3:]) - np.array(a[3:])))))
    return pos, rot


def make_test_cfg():
    data = yaml.safe_load((GO_ARM_DIR / "config/go_arm.yaml").read_text(encoding="utf-8"))
    data["pick_and_place_node"]["home_pose"] = list(HOME_XYZRPY)
    data["pick_and_place_node"]["stow_pose"] = list(STOW_XYZRPY)
    data["teach"]["still_window"] = 0.2
    data["grasp"]["debug_save_images"] = False
    return data


def wait_until(predicate, what, timeout):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("等待 %s 超时（%.0fs）" % (what, timeout))
        time.sleep(0.1)


def run_all():
    rclpy.init()
    world = FakeArmChain()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(world)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    interp_proc = None

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_data = make_test_cfg()

            # ---- 1. 插值节点没起：发指令必须直接报错 ----
            # （放在起插值节点之前测。节点刚退出时 DDS 的在线列表要过一阵才更新，那种情形这里测不了）
            time.sleep(0.5)  # 给 DDS 发现留点时间
            assert world.count_subscribers("/arm_cmd_li") == 0, \
                "已经有一个插值节点在本 ROS 域里运行（上次的测试没退干净？）。两个插值节点会同时往 /arm_cmd 发，先停掉它"
            probe = Node("dryrun_no_listener")
            executor.add_node(probe)
            try:
                ArxLink(probe, backend=BACKEND_INTERPOLATED).move_to(poses.xyzrpy_to_matrix(HOME_XYZRPY))
                raise AssertionError("插值节点没在运行，ArxLink 发指令却没有报错")
            except RuntimeError as exc:
                assert "没有订阅者" in str(exc) and "插值节点" in str(exc), f"报错内容不对: {exc}"
            finally:
                executor.remove_node(probe)
                probe.destroy_node()
            print("[PASS] 1/5 插值节点没起时，调试工具发指令直接报错，不空等到位超时")
            world.start_cmd_li_log()

            # ---- 2. 官方插值节点（真进程）：调试工具的指令经它限速后到 X5Controller ----
            interp_exe = Path(get_package_prefix("arx_x5_controller")) / "lib" / "arx_x5_controller" / \
                "robot_cmd_interpolation_node"
            interp_proc = subprocess.Popen([str(interp_exe)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            wait_until(lambda: world.count_subscribers("/arm_cmd_li") >= 2, "插值节点订阅 /arm_cmd_li", 20.0)

            # ---- 3. drag_teach_node 实测（经插值节点，切模式）----
            import drag_teach_node as dtn
            import go2_grasp_node as ggn
            import grasp_debug_node as gdn

            dtn.DepthSelfAligner = gdn.DepthSelfAligner = ggn.DepthSelfAligner = FakeAligner
            teach_node = dtn.DragTeachNode("手电筒", "geometric", cfg_data=cfg_data)
            assert teach_node.arm.backend == "interpolated", \
                f"drag_teach_node 默认后端应为 interpolated，实际 {teach_node.arm.backend}"
            corr_file = tmp_path / "geo_flashlight_correction.npy"
            teach_node.teacher._corrections["手电筒"] = corr_file
            teach_node.teacher._records_root = tmp_path / "teach_records"
            teach_node.estimate_predict_pose = lambda: (PRED_TARGET.copy(), "几何法(stub)")

            answers = iter(["", ""])

            def fake_teach_input(prompt):
                ans = next(answers)
                if "手拖机械臂" in prompt:
                    # 人手拖到位需要时间。插值节点收到 mode=3 之前还在发 mode=4，最后几条在路上，
                    # 拖得太快会被它们拉回原处
                    time.sleep(0.3)
                    world.set_dragged_pose(TAUGHT_POSE)
                return ans

            teach_node.teacher._input = fake_teach_input
            cmd_len = len(world.cmd_log)
            executor.add_node(teach_node)
            teach_node.run()
            executor.remove_node(teach_node)
            teach_node.destroy_node()

            assert corr_file.is_file(), "drag_teach 未写出修正矩阵"
            T_corr = np.load(corr_file)
            np.testing.assert_allclose(PRED_TARGET @ T_corr, TAUGHT_POSE, atol=5e-3)
            li_modes = [m for m, _, _ in world.li_log]
            assert li_modes[0] == 4 and 3 in li_modes and li_modes[-1] == 5, \
                f"调试工具交给插值节点的模式序列不对: 开头{li_modes[:2]} 结尾{li_modes[-3:]}"
            modes_seen = [m for m, _, _ in world.cmd_log[cmd_len:]]
            assert 3 in modes_seen and modes_seen[-1] == 5, \
                f"插值节点没把重力补偿→位置保持透传给 X5Controller: {modes_seen[-5:]}"
            # 起点→Home 是 0.21m 的整段目标，直发时 /arm_cmd 上一步到位；经插值节点必须是小步推进
            step_m, step_rad = biggest_step(world.cmd_log[cmd_len:])
            assert step_m < LIMITER_MAX_STEP_M and step_rad < LIMITER_MAX_STEP_RAD, \
                f"X5Controller 收到的目标跳变过大，插值节点没起作用: {step_m * 1000:.1f}mm / {step_rad:.3f}rad"
            print("[PASS] 2/5 drag_teach_node（经官方插值节点）: 一条指令→小步推进回 Home→检测→重力补偿拖动"
                  f"→静止采样→保存修正→恢复保持（最大单步 {step_m * 1000:.1f}mm / {step_rad * 1000:.1f}mrad）")

            # ---- 4. grasp_debug_node 实测（经插值节点）----
            world.pose_log.clear()
            li_len, cmd_len = len(world.li_log), len(world.cmd_log)
            debug_node = gdn.GraspDebugNode(
                "手电筒", method="geometric", use_correction=True, cfg_data=cfg_data,
                input_fn=lambda _p: "",
            )
            assert debug_node.arm.backend == "interpolated", \
                f"grasp_debug_node 默认后端应为 interpolated，实际 {debug_node.arm.backend}"
            debug_node._grasp["geometric_corrections"]["手电筒"] = corr_file
            debug_node.estimate_target = lambda: (PRED_TARGET.copy(), TAUGHT_POSE.copy())
            executor.add_node(debug_node)
            debug_node.run()
            executor.remove_node(debug_node)
            debug_node.destroy_node()

            assert not world.pose_log, "调试节点不应往 /arm/target_pose 发，那是 go2_grasp + visual_grasp 的入口"
            li = world.li_log[li_len:]
            assert li and all(m == 4 for m, _, _ in li), \
                f"调试节点交给插值节点的指令应全是 mode=4: {[m for m, _, _ in li]}"
            grips = [g for _, _, g in li]
            assert abs(grips[0] - GRIPPER_OPEN_CMD) < 1e-6, f"到位之前夹爪应张开: {grips[0]}"
            closes = [i for i, g in enumerate(grips) if abs(g - GRIPPER_CLOSE_CMD) < 1e-6]
            assert closes, "调试节点没有闭合夹爪"
            first = closes[0]
            assert all(abs(g - GRIPPER_OPEN_CMD) < 1e-6 for g in grips[:first]), "闭合之前夹爪应保持张开"
            assert all(abs(g - GRIPPER_CLOSE_CMD) < 1e-6 for g in grips[first:]), "闭合之后夹爪应保持闭合"
            np.testing.assert_allclose(li[first][1], poses.matrix_to_xyzrpy(TAUGHT_POSE), atol=1e-5)
            step_m, step_rad = biggest_step(world.cmd_log[cmd_len:])
            assert step_m < LIMITER_MAX_STEP_M and step_rad < LIMITER_MAX_STEP_RAD, \
                f"X5Controller 收到的目标跳变过大，插值节点没起作用: {step_m * 1000:.1f}mm / {step_rad:.3f}rad"
            np.testing.assert_allclose(world.cur_end[:3], HOME_XYZRPY[:3], atol=0.03)
            print("[PASS] 3/5 grasp_debug_node（经官方插值节点）: Home→Approach→抓取点→闭合夹爪"
                  f"→抬升→返回 Home（夹爪保持闭合；最大单步 {step_m * 1000:.1f}mm / {step_rad * 1000:.1f}mrad）")

            # ---- 调试工具和官方链路（go2_grasp → visual_grasp）不能同时开：停掉插值节点 ----
            interp_proc.send_signal(signal.SIGINT)
            try:
                interp_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                interp_proc.kill()

            def cmd_stream_stopped():
                n = len(world.cmd_log)
                time.sleep(0.5)
                return len(world.cmd_log) == n

            wait_until(cmd_stream_stopped, "插值节点停止发 /arm_cmd", 10.0)

            # ---- 6. 真实 C++ go2_grasp + go2_grasp_node 全链路实测 ----
            world.pose_log.clear()
            world.gripper_log.clear()
            cmd_log_len = len(world.cmd_log)
            # 直接起可执行文件，不经 ros2 run：ros2 run 只转发 Ctrl-C，测试被中断时会留下孤儿节点
            exe = Path(get_package_prefix("go2_arm")) / "lib" / "go2_arm" / "go2_grasp"
            cpp_cmd = [
                str(exe),
                "--ros-args",
                "-p", "home_pose:=[%s]" % ",".join(str(v) for v in HOME_XYZRPY),
                "-p", "stow_pose:=[%s]" % ",".join(str(v) for v in STOW_XYZRPY),
                "-p", "gripper_open_cmd:=5.0",
                "-p", "gripper_close_cmd:=1.4",
                "-p", "gripper_close_width:=0.0",
                "-p", "wait_timeout_sec:=20.0",
            ]
            cpp_proc = subprocess.Popen(cpp_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                grasp_node = ggn.Go2GraspNode(cfg_data=cfg_data)
                grasp_node._grasp["geometric_corrections"]["手电筒"] = corr_file
                grasp_node._grasp["geometric_corrections"]["手榴弹"] = corr_file
                # 预测位姿叠加示教修正（inv(PRED) @ TAUGHT）后，发给执行器的目标正好是 TAUGHT_POSE
                grasp_node._estimate_geometric = lambda **kw: PRED_TARGET.copy()
                executor.add_node(grasp_node)

                driver = Node("dryrun_driver")
                results = []
                cmd_pub = driver.create_publisher(String, "/grasp_command", 10)
                driver.create_subscription(Bool, "/grasp_result", lambda m: results.append(bool(m.data)), 10)
                executor.add_node(driver)

                # 等相机数据就绪和 go2_grasp 完成启动回 Home
                wait_until(
                    lambda: (grasp_node.rgb_image is not None and grasp_node.camera_intrinsics is not None
                             and np.linalg.norm(world.cur_end[:3] - HOME_XYZRPY[:3]) < 0.03),
                    "go2_grasp 启动回 Home", 20.0)
                # 深度图已从 16UC1 毫米换算成米
                np.testing.assert_allclose(grasp_node.depth_image, 0.35, atol=1e-6)
                assert grasp_node.depth_image.dtype == np.float32
                time.sleep(1.5)  # 等 go2_grasp 的 start() 收尾

                def wait_result(count, what):
                    wait_until(lambda: len(results) >= count, what, 30.0)

                # 第一次抓取：Home 拍照 → 抓完回位
                n_bbox = world.bbox_calls
                cmd_pub.publish(String(data="抓取手电筒"))
                wait_result(1, "第一次抓取结果")
                assert results == [True], f"第一次抓取期望成功，实际 {results}"
                assert world.bbox_calls == n_bbox + 1, "未实际调用 /fm9g_bbox_detect 服务"
                assert any(abs(g - GRIPPER_CLOSE_CMD) < 1e-6 for g in world.gripper_log), \
                    f"go2_grasp 未执行闭合夹爪: {sorted(set(round(g, 2) for g in world.gripper_log))}"
                np.testing.assert_allclose(world.cur_end[:3], STOW_XYZRPY[:3], atol=0.05)
                print("[PASS] 4/5 go2_grasp(C++) + go2_grasp_node: /grasp_command→Home 拍照→BBOX→估计→"
                      "Approach→Descent→闭爪→回位→/grasp_result=True")

                # 第二次抓取：臂停在回位姿态，必须先经 go_home 回到 Home 才拍照
                n_bbox = world.bbox_calls
                cmd_pub.publish(String(data="抓取手雷"))
                wait_result(2, "第二次抓取结果")
                assert results == [True, True], f"第二次抓取期望成功，实际 {results}"
                assert world.bbox_calls == n_bbox + 1, "第二次抓取未调用 /fm9g_bbox_detect 服务"
                np.testing.assert_allclose(world.bbox_arm_pos[-1][:3], HOME_XYZRPY[:3], atol=0.05)
                assert len(world.cmd_log) == cmd_log_len, "go2_grasp 走官方链路，不应直发 /arm_cmd"
                print("[PASS] 5/5 回位后再次抓取: go_home 服务把臂送回 Home 后才拍照，流程照常完成")
            finally:
                cpp_proc.send_signal(signal.SIGINT)
                try:
                    cpp_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    cpp_proc.kill()
                    cpp_proc.wait(timeout=5)
    finally:
        # 测试中途失败也要停掉自己起的插值节点，否则它留在本 ROS 域里干扰下一次运行
        if interp_proc is not None and interp_proc.poll() is None:
            interp_proc.send_signal(signal.SIGINT)
            try:
                interp_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                interp_proc.kill()
        executor.shutdown()
        world.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    run_all()
    print("全部通过")
