#!/usr/bin/env python3
"""ROS2 假环境端到端验证（不接硬件）：真进程 go2_grasp + go2_grasp_node + drag_teach_node + grasp_debug_node。

前提：先 source 两个工作区的 install/setup.bash（ARX_X5/ROS2/X5_ws 和 Go2），用系统 python3 运行：
    python3 tests/ros2_dryrun_go_arm.py
默认在 ROS_DOMAIN_ID=42 里跑（可用环境变量改），免得和真机上正在跑的节点互相干扰。

本机 python 没有 open3d 时会在 import 前挂一个最小占位，并在调用层 mock 位姿估计输出。重点实测：
  1. 真实 ROS2 通信：/arm/target_pose、/arm/target_gripper（官方链路入口）、/arm_cmd（直连 X5Controller）、
     /arm_status、RealSense 相机话题（16UC1 毫米深度）、/fm9g_bbox_detect、/go2_arm/go_home、
     /grasp_command、/arm_end_pose_quaternion、/pick_place_result、/grasp_result
  2. 真实 C++ go2_grasp 进程：钉住当前位姿 → 回 Home → 收抓取目标 → Approach → Descent → 闭爪 → 回位 → 发成功；
     第二次抓取前先响应 go_home 回到 Home 再拍照
  3. drag_teach_node（直发 /arm_cmd）：回 Home → 拍照调检测 → 切 mode=3 → 手拖到位静止采样 → 写修正 → 切回 mode=5
  4. grasp_debug_node（走官方链路）：回 Home → 估计 → 走到 Approach/目标（夹爪保持张开）→ 回车回 Home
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

START_XYZRPY = [0.0, 0.0, 0.10, 0.0, 0.0, 0.0]
HOME_XYZRPY = [0.15, 0.0, 0.25, 0.0, 0.4, 0.0]
STOW_XYZRPY = [0.0, 0.0, 0.10, 0.0, 0.0, 0.0]
PRED_TARGET = poses.xyzrpy_to_matrix([0.22, -0.05, 0.15, 0.1, 0.3, -0.2])
TAUGHT_POSE = poses.xyzrpy_to_matrix([0.20, -0.03, 0.14, 0.1, 0.3, -0.2])
GRIPPER_OPEN_CMD = 5.0     # 官方 2023 版：张开
GRIPPER_CLOSE_CMD = 1.4    # 官方 2023 版：闭合


class FakeArmChain(Node):
    """假的官方臂链路（visual_grasp → 限速插值 → X5Controller）+ 假 RealSense + 假 BBOX 服务。"""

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
        # 官方链路入口收到的东西 / 直连 /arm_cmd 收到的东西
        self.pose_log = []
        self.gripper_log = []
        self.cmd_log = []
        self.bbox_calls = 0
        self.bbox_arm_pos = []

        self.status_pub = self.create_publisher(RobotStatus, "/arm_status", 10)
        self.create_subscription(Float32MultiArray, "/arm/target_pose", self._on_target_pose, 10)
        self.create_subscription(Float32, "/arm/target_gripper", self._on_target_gripper, 10)
        self.create_subscription(RobotCmd, "/arm_cmd", self._on_cmd, 10)

        self.rgb_pub = self.create_publisher(Image, "/camera/color/image_raw", 10)
        self.depth_pub = self.create_publisher(Image, "/camera/aligned_depth_to_color/image_raw", 10)
        self.info_pub = self.create_publisher(CameraInfo, "/camera/color/camera_info", 10)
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

    def set_dragged_pose(self, T):
        with self.lock:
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
        # RealSense 的样子：彩色 bgr8，对齐深度是 16UC1 毫米
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        depth_mm = np.full((120, 160), 350, dtype=np.uint16)
        info = CameraInfo()
        info.width, info.height = 160, 120
        info.k = [200.0, 0.0, 80.0, 0.0, 200.0, 60.0, 0.0, 0.0, 1.0]
        self.rgb_pub.publish(self.bridge.cv2_to_imgmsg(rgb, encoding="bgr8"))
        self.depth_pub.publish(self.bridge.cv2_to_imgmsg(depth_mm, encoding="16UC1"))
        self.info_pub.publish(info)

    def _on_bbox(self, req, res):
        with self.lock:
            self.bbox_calls += 1
            self.bbox_arm_pos.append(self.cur_end.copy())
        res.success = True
        res.error_message = ""
        res.bbox_xyxy = [40, 24, 120, 96]
        return res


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

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_data = make_test_cfg()

            # ---- 1. drag_teach_node 实测（直发 /arm_cmd，切模式）----
            import drag_teach_node as dtn

            teach_node = dtn.DragTeachNode("手电筒", "geometric", cfg_data=cfg_data)
            corr_file = tmp_path / "geo_flashlight_correction.npy"
            teach_node.teacher._corrections["手电筒"] = corr_file
            teach_node.teacher._records_root = tmp_path / "teach_records"
            teach_node.estimate_predict_pose = lambda: (PRED_TARGET.copy(), "几何法(stub)")

            answers = iter(["", ""])

            def fake_teach_input(prompt):
                ans = next(answers)
                if "手拖机械臂" in prompt:
                    world.set_dragged_pose(TAUGHT_POSE)
                return ans

            teach_node.teacher._input = fake_teach_input
            executor.add_node(teach_node)
            teach_node.run()
            executor.remove_node(teach_node)
            teach_node.destroy_node()

            assert corr_file.is_file(), "drag_teach 未写出修正矩阵"
            T_corr = np.load(corr_file)
            np.testing.assert_allclose(PRED_TARGET @ T_corr, TAUGHT_POSE, atol=5e-3)
            modes_seen = [m for m, _, _ in world.cmd_log]
            assert 3 in modes_seen and modes_seen[-1] == 5, f"未见重力补偿→位置保持切换: {modes_seen[-5:]}"
            print("[PASS] 1/4 drag_teach_node（直发 /arm_cmd）: Home→检测→重力补偿拖动→静止采样→保存修正→恢复保持")

            # ---- 2. grasp_debug_node 实测（走官方链路）----
            import grasp_debug_node as gdn

            world.pose_log.clear()
            world.gripper_log.clear()
            cmd_log_len = len(world.cmd_log)
            debug_node = gdn.GraspDebugNode(
                "手电筒", method="geometric", use_correction=True, cfg_data=cfg_data,
                input_fn=lambda _p: "",
            )
            debug_node._grasp["geometric_corrections"]["手电筒"] = corr_file
            debug_node.estimate_target = lambda: (PRED_TARGET.copy(), TAUGHT_POSE.copy())
            executor.add_node(debug_node)
            debug_node.run()
            executor.remove_node(debug_node)
            debug_node.destroy_node()

            assert len(world.cmd_log) == cmd_log_len, "调试节点走官方链路，不应直发 /arm_cmd"
            assert world.pose_log, "调试节点没有经 /arm/target_pose 发目标"
            assert world.gripper_log and all(abs(g - GRIPPER_OPEN_CMD) < 1e-6 for g in world.gripper_log), \
                f"调试节点意外闭合了夹爪: {set(world.gripper_log)}"
            np.testing.assert_allclose(world.cur_end[:3], HOME_XYZRPY[:3], atol=0.03)
            print("[PASS] 2/4 grasp_debug_node（走官方链路）: Home→Approach→目标（未闭爪）→回车→返回 Home")

            # ---- 3. 真实 C++ go2_grasp + go2_grasp_node 全链路实测 ----
            import go2_grasp_node as ggn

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
                print("[PASS] 3/4 go2_grasp(C++) + go2_grasp_node: /grasp_command→Home 拍照→BBOX→估计→"
                      "Approach→Descent→闭爪→回位→/grasp_result=True")

                # 第二次抓取：臂停在回位姿态，必须先经 go_home 回到 Home 才拍照
                n_bbox = world.bbox_calls
                cmd_pub.publish(String(data="抓取手雷"))
                wait_result(2, "第二次抓取结果")
                assert results == [True, True], f"第二次抓取期望成功，实际 {results}"
                assert world.bbox_calls == n_bbox + 1, "第二次抓取未调用 /fm9g_bbox_detect 服务"
                np.testing.assert_allclose(world.bbox_arm_pos[-1][:3], HOME_XYZRPY[:3], atol=0.05)
                assert len(world.cmd_log) == cmd_log_len, "go2_grasp 走官方链路，不应直发 /arm_cmd"
                print("[PASS] 4/4 回位后再次抓取: go_home 服务把臂送回 Home 后才拍照，流程照常完成")
            finally:
                cpp_proc.send_signal(signal.SIGINT)
                try:
                    cpp_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    cpp_proc.kill()
                    cpp_proc.wait(timeout=5)
    finally:
        executor.shutdown()
        world.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    run_all()
    print("全部通过")
