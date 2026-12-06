#!/usr/bin/env python3
"""ROS2 假环境端到端验证（不接硬件）：go2_brain + 真进程 tools/mock_vlm_server.py + 假的 Nav2 action 服务。

前提：先 source Go2 工作区的 install/setup.bash（用到 go2_arm 的 BBoxDetect），用系统 python3 运行：
    python3 tests/ros2_dryrun_brain.py
默认在 ROS_DOMAIN_ID=42 里跑（可用环境变量改），免得和真机上正在跑的节点互相干扰。

重点实测：
  1. 真实 HTTP：指令解析和 BBOX 检测两个接口（图片以 JPEG base64 上传）都发给假的大模型服务
  2. BBOX 检测服务 /fm9g_bbox_detect：模型回的 0~1000 归一化框换算成像素框
  3. 导航：目标经 navigate_to_pose action 发给 Nav2；到达返回 True，被拒/中止/超时返回 False，超时会取消
  4. 抓取：发 /grasp_command，收到 /grasp_result 才算结束；超时返回 False
  5. 终端输入循环：上一个任务结束后才处理下一条指令
"""
import math
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

# 和真机上正在跑的节点隔离开（必须在 import rclpy 之前设置）
os.environ.setdefault("ROS_DOMAIN_ID", "42")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Go2/src/go2_brain/scripts"))
sys.path.insert(0, str(ROOT / "Go2/src/go2_arm"))  # modules.ros2.cvbridge

import rclpy
from modules.ros2.cvbridge import CvBridge
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionServer, GoalResponse
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String

import go2_brain as gb
from go2_arm.srv import BBoxDetect


class FakeNav2(Node):
    """假的 Nav2：navigate_to_pose action。x<0 拒收，y==99 中途失败，(2, 2) 走得很慢（测超时），其余半秒后到达。"""

    SLOW_GOAL = (2.0, 2.0)

    def __init__(self):
        super().__init__("fake_nav2")
        self.lock = threading.Lock()
        self.goals = []
        self.outcomes = []
        self.action_server = ActionServer(
            self, NavigateToPose, "navigate_to_pose",
            execute_callback=self.execute, goal_callback=self.goal_callback)

    def goal_callback(self, goal_request):
        with self.lock:
            reject = goal_request.pose.pose.position.x < 0.0
        # ACCEPT 在 Foxy 和 Humble 里都有（Foxy 没有 EXECUTE）
        return GoalResponse.REJECT if reject else GoalResponse.ACCEPT

    def execute(self, goal_handle):
        pose = goal_handle.request.pose
        x, y = pose.pose.position.x, pose.pose.position.y
        with self.lock:
            self.goals.append((x, y, pose.pose.orientation.z, pose.header.frame_id))
        time.sleep(5.0 if (x, y) == self.SLOW_GOAL else 0.5)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
            outcome = "canceled"
        elif y == 99.0:
            goal_handle.abort()
            outcome = "aborted"
        else:
            goal_handle.succeed()
            outcome = "succeeded"
        with self.lock:
            self.outcomes.append(outcome)
        return NavigateToPose.Result()


class GraspResponder(Node):
    """假的抓取视觉节点：收到 /grasp_command 后回一个 /grasp_result（auto_reply 为 None 时不回）。"""

    def __init__(self, auto_reply=True, delay=0.3):
        super().__init__("fake_grasp_responder")
        self.commands = []
        self.auto_reply = auto_reply
        self.delay = delay
        self.result_pub = self.create_publisher(Bool, "/grasp_result", 10)
        self.create_subscription(String, "/grasp_command", self._on_command, 10)

    def _on_command(self, msg: String):
        self.commands.append(msg.data)
        reply = self.auto_reply
        if reply is None:
            return

        def answer():
            time.sleep(self.delay)
            self.result_pub.publish(Bool(data=bool(reply)))

        threading.Thread(target=answer, daemon=True).start()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_mock_vlm():
    port = free_port()
    proc = subprocess.Popen([sys.executable, str(ROOT / "tools/mock_vlm_server.py"), "--port", str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=1.0) as resp:
                if resp.status == 200:
                    return proc, port
        except OSError:
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("假的大模型服务没起来")


def run_all():
    mock_proc, port = start_mock_vlm()
    nodes, executor, context_ready = [], None, False
    try:
        rclpy.init(args=["--ros-args", "-p", "vlm_url:=http://127.0.0.1:%d" % port])
        context_ready = True
        brain = gb.Go2BrainNode(start_cli=False)
        nav2 = FakeNav2()
        responder = GraspResponder()
        nodes = [brain, nav2, responder]
        executor = MultiThreadedExecutor(num_threads=8)
        for node in nodes:
            executor.add_node(node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()

        # ---- 1. 指令解析（HTTP /route）----
        pred = brain.resolve_task("导航到手电筒桌子")
        assert pred == {"task": "nav", "x": 5.28, "y": 3.65, "yaw": 1.57}, pred
        pred = brain.resolve_task("抓取军用手电筒")
        assert pred == {"task": "grasp", "target": "手电筒"}, pred
        assert brain.resolve_task("随便说点废话") is None, "解析失败 3 次后应返回 None"
        print("[PASS] 1/6 指令解析经 HTTP 发给服务器，JSON 提取正确；失败 3 次放弃")

        # ---- 2. BBOX 检测服务（HTTP /bbox + JPEG 上传）----
        bridge = CvBridge()
        client = brain.create_client(BBoxDetect, "/fm9g_bbox_detect")
        assert client.wait_for_service(timeout_sec=10.0)
        req = BBoxDetect.Request()
        req.image = bridge.cv2_to_imgmsg(np.zeros((120, 160, 3), dtype=np.uint8), encoding="bgr8")
        req.query = "请框出图中的手电筒。只输出一个 <box>。"
        future = client.call_async(req)
        deadline = time.monotonic() + 15.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        res = future.result()
        # 假服务固定回 <box>250 200 750 800</box>（0~1000），按 160×120 换算成像素
        assert res.success and list(res.bbox_xyxy) == [40, 24, 120, 96], (res.success, res.error_message, list(res.bbox_xyxy))
        print("[PASS] 2/6 BBOX 检测服务：图片上传服务器，归一化框换算成像素框 [40, 24, 120, 96]")

        # ---- 3. 导航：到达 / 被拒 / 中途失败 / 超时取消 ----
        t0 = time.monotonic()
        assert brain.dispatch_task({"task": "nav", "x": 1.9, "y": 8.24, "yaw": 0.0}) is True
        assert time.monotonic() - t0 >= 0.4, "导航必须等到 Nav2 返回结果才结束"
        x, y, qz, frame = nav2.goals[-1]
        np.testing.assert_allclose([x, y, qz], [1.9, 8.24, 0.0], atol=1e-9)
        assert frame == "map"
        assert nav2.outcomes[-1] == "succeeded"
        assert brain.dispatch_task({"task": "nav", "x": -1.0, "y": 0.0, "yaw": 0.0}) is False
        assert brain.dispatch_task({"task": "nav", "x": 3.0, "y": 99.0, "yaw": 0.0}) is False
        brain._nav_timeout = 0.5
        t0 = time.monotonic()
        n_outcomes = len(nav2.outcomes)
        assert brain.dispatch_task({"task": "nav", "x": 2.0, "y": 2.0, "yaw": 0.0}) is False
        assert time.monotonic() - t0 < 3.0, "超时后应当及时返回，而不是等 Nav2 走完"
        assert brain.dispatch_task({"task": "nav", "x": "abc", "y": 2.0, "yaw": 0.0}) is False
        brain._nav_timeout = 180.0
        # 假 Nav2 上那个慢目标还在走：等它自己结束，不然收尾时它会去碰已经销毁的 action server
        deadline = time.monotonic() + 15.0
        while len(nav2.outcomes) == n_outcomes and time.monotonic() < deadline:
            time.sleep(0.1)
        assert len(nav2.outcomes) > n_outcomes, "假 Nav2 的慢目标没有结束"
        print("[PASS] 3/6 导航走 navigate_to_pose action：到达=True，被拒/中途失败/超时/非法坐标=False，超时会取消")

        # ---- 4. 抓取：等结果 / 失败 / 超时 ----
        assert brain.dispatch_task({"task": "grasp", "target": "手电筒"}) is True
        assert responder.commands == ["抓取手电筒"], responder.commands
        responder.auto_reply = False
        assert brain.dispatch_task({"task": "grasp", "target": "手榴弹"}) is False
        responder.auto_reply = None
        brain._grasp_timeout = 0.6
        assert brain.dispatch_task({"task": "grasp", "target": "烟雾弹"}) is False
        assert responder.commands == ["抓取手电筒", "抓取手榴弹", "抓取烟雾弹"], responder.commands
        assert brain.dispatch_task({"task": "grasp", "target": ""}) is False
        brain._grasp_timeout = 120.0
        responder.auto_reply = True
        print("[PASS] 4/6 抓取发 /grasp_command 并等 /grasp_result：成功=True，失败/超时/缺 target=False")

        # ---- 5. 终端输入循环：一个任务结束后才收下一条 ----
        starts, ends, outcomes = [], [], []
        original = brain.dispatch_task

        def timed_dispatch(pred, user_cmd=""):
            starts.append((time.monotonic(), pred))
            done = original(pred, user_cmd)
            outcomes.append(done)
            ends.append(time.monotonic())
            return done

        brain.dispatch_task = timed_dispatch
        commands = iter(["导航到终点", "抓手雷", "导航到烟雾弹桌子"])
        never = threading.Event()

        def fake_input(_prompt=""):
            try:
                return next(commands)
            except StopIteration:
                never.wait(60.0)   # 之后一直阻塞，相当于用户不再输入
                raise EOFError

        gb.input = fake_input
        threading.Thread(target=brain._command_thread, daemon=True).start()
        deadline = time.monotonic() + 20.0
        while len(ends) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(ends) == 3, "三条指令没有被依次处理完"
        assert outcomes == [True, True, True], outcomes
        assert starts[1][0] >= ends[0] and starts[2][0] >= ends[1], "下一条指令在上一个任务结束前就开始执行了"
        assert [pred["task"] for _, pred in starts] == ["nav", "grasp", "nav"]
        # 两条导航分别是"终点"和"烟雾弹桌子"
        np.testing.assert_allclose(nav2.goals[-2][:2], [1.90, 8.24], atol=1e-9)
        np.testing.assert_allclose(nav2.goals[-1][:3], [0.05, 6.99, math.sin(1.57 / 2.0)], atol=1e-6)
        assert responder.commands[-1] == "抓取手榴弹"
        assert brain.grasp_in_progress is False
        print("[PASS] 5/6 终端输入循环：导航→抓取→导航依次执行，上一条结束后才开始下一条")

        # ---- 6. 模型服务挂掉时的表现 ----
        mock_proc.terminate()
        mock_proc.wait(timeout=5.0)
        assert brain.resolve_task("抓取手电筒") is None
        future = client.call_async(req)
        deadline = time.monotonic() + 15.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        res = future.result()
        assert res.success is False and "大模型服务器" in res.error_message, res.error_message
        print("[PASS] 6/6 服务器连不上：指令解析返回 None，BBOX 服务返回失败并说明原因，进程不崩")
    finally:
        # 节点没建起来（比如参数不兼容）时也要收干净，不然假服务器会留在后台
        try:
            if executor is not None:
                executor.shutdown()
            for node in nodes:
                node.destroy_node()
            if context_ready and rclpy.ok():
                rclpy.shutdown()
        finally:
            if mock_proc.poll() is None:
                mock_proc.terminate()
                try:
                    mock_proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    mock_proc.kill()


if __name__ == "__main__":
    run_all()
    print("全部通过")
