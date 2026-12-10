#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
* 2026无人系统具身智能算法挑战赛 专用代码
* 版权所有 (c) 2026 无人系统具身智能算法挑战赛组委会
*
* 本源码仅限本赛事参赛团队在比赛过程中使用，
* 禁止任何形式的商业用途、非授权传播或用于其他非比赛场景。
*
* 依照 GNU 通用公共许可证（GPL）条款授权：
* 参赛者可基于赛事目的对源码进行修改和扩展，
* 但修改后的代码仍受限于本声明的约束条款。
*
* 本源码按"现状"提供，组委会不承担任何明示或暗示的担保责任，
* 包括但不限于适销性或特定用途适用性的担保。
"""
"""任务调度节点（NX 端，ROS2）：终端输入指令 → 服务器上的九格模型解析 → 分发导航/抓取 → 等任务结束 → 再收下一条。

模型不在本机：指令解析和 BBOX 检测都是 HTTP 请求发给服务器（接口见下；tools/mock_vlm_server.py 是测试用的假服务）。
    POST /route  {"prompt": <str>}                          → {"response": <模型原始输出 str>}
    POST /bbox   {"query": <str>, "image_jpeg": <base64>}   → {"response": <含 <box>x1 y1 x2 y2</box> 的 str>}

导航：把目标点交给官方导航（go2_nav，Nav2 的 navigate_to_pose action）并等它返回到达/中止/取消。
抓取：发 /grasp_command 给 go2_grasp_node，收 /grasp_result。
一次只做一件事：上一个任务结束（或超时）后才提示输入下一条指令。

用法：
    ros2 run go2_brain go2_brain.py
    ros2 run go2_brain go2_brain.py --ros-args -p vlm_url:=http://<服务器IP>:8000
（也可以用环境变量 VLM_SERVER_URL 指定服务器地址）
"""
import base64
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

import cv2
import rclpy
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge, CvBridgeError  # 必须在上面 import cv2 之后（NX 上先导 numpy 会让 cv_bridge_boost 初始化失败）
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String

from go2_arm.srv import BBoxDetect

DEFAULT_VLM_URL = os.environ.get("VLM_SERVER_URL", "http://127.0.0.1:8000")

# TODO(真机确认)：坐标是仿真值，现场打点后替换。
#
# 管道段故意拆成「入口 / 管道中 / 出口」三个独立导航点，每到一点都是一次
# 独立的 NavigateToPose 任务：到点停车、任务结束、等操作者下发下一条。
# 原因是窄管里 TEB 中途纠偏失败就没有退路，分段停车让操作者能在每个口子上
# 确认位姿再决定是否继续。管道中这个点必须落在管壁段内（两侧都是墙的位置），
# 否则规划器会判定"绕过去比穿过去更便宜"而不进管。
SYSTEM_PROMPT = """你是机器狗任务助手，根据指令判断任务类型并解析目标。
已知导航点：
- "管道入口": (6.03, 1.62)
- "管道中": (6.03, 2.60)
- "管道出口": (6.03, 3.50)
- "手榴弹桌子": (0.03, 1.54)
- "手电筒桌子": (5.28, 3.65)
- "烟雾弹桌子": (0.05, 6.99)
- "终点": (1.90, 8.24)
已知物资：一号物资=军用手电筒，二号物资=手雷，三号物资=烟雾弹
规则：导航需输出坐标，除终点朝向为 0 外，其余朝向统一为 1.57。只返回 JSON：
导航 {"task":"nav","x":..,"y":..,"yaw":..}；
抓取 {"task":"grasp","target":".."}"""

ROUTE_MAX_ATTEMPTS = 3


def parse_task_json(response: str):
    """从模型回复中提取任务 JSON，失败返回 None。"""
    if not response:
        return None
    m = re.search(r"\{.*\}", response, re.DOTALL)
    if not m:
        return None
    try:
        pred = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return pred if isinstance(pred, dict) and "task" in pred else None


def parse_bbox_from_text(text: str, img_w: int, img_h: int):
    """从 <box>x1 y1 x2 y2</box>（0~1000 归一化坐标）提取像素框 [x1, y1, x2, y2]。"""
    match = re.search(r"<box>\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)\s*</box>", str(text))
    if not match:
        return None
    nx1, ny1, nx2, ny2 = map(int, match.groups())
    x1 = max(0, min(int(nx1 / 1000.0 * img_w), img_w - 1))
    y1 = max(0, min(int(ny1 / 1000.0 * img_h), img_h - 1))
    x2 = max(0, min(int(nx2 / 1000.0 * img_w), img_w - 1))
    y2 = max(0, min(int(ny2 / 1000.0 * img_h), img_h - 1))
    return [x1, y1, x2, y2]


class VlmError(RuntimeError):
    """服务器不可达、返回内容不对，或请求被拒绝。"""


class VlmClient:
    """九格模型服务器的 HTTP 客户端。两个接口都返回模型的原始文本，解析留在调用方。"""

    def __init__(self, base_url, timeout=60.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def route(self, prompt):
        return self._post("/route", {"prompt": prompt})

    def bbox(self, jpeg_bytes, query):
        payload = {"query": query, "image_jpeg": base64.b64encode(jpeg_bytes).decode("ascii")}
        return self._post("/bbox", payload)

    def _post(self, path, payload):
        request = urllib.request.Request(
            self._base + path, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise VlmError("服务器拒绝请求（HTTP %s）: %s"
                           % (exc.code, exc.read().decode("utf-8", "replace")[:200]))
        except (urllib.error.URLError, OSError) as exc:
            raise VlmError("连不上大模型服务器 %s%s: %s" % (self._base, path, exc))
        except ValueError as exc:
            raise VlmError("服务器返回的不是 JSON: %s" % exc)
        if not isinstance(body, dict) or "response" not in body:
            raise VlmError("服务器返回里没有 response 字段: %r" % (body,))
        return str(body["response"])


class Go2BrainNode(Node):
    def __init__(self, start_cli=True):
        super().__init__("go2_brain")
        self.get_logger().info(f"Python exec: {sys.executable}")

        cb_group = ReentrantCallbackGroup()
        self.bridge = CvBridge()

        vlm_url = self.declare_parameter("vlm_url", DEFAULT_VLM_URL).value
        vlm_timeout = self.declare_parameter("vlm_timeout_sec", 60.0).value
        self._nav_frame = self.declare_parameter("nav_frame_id", "map").value
        self._nav_timeout = self.declare_parameter("nav_timeout_sec", 180.0).value
        self._grasp_timeout = self.declare_parameter("grasp_timeout_sec", 120.0).value
        self._vlm = VlmClient(vlm_url, timeout=vlm_timeout)
        self.get_logger().info(f"大模型服务器: {vlm_url}")

        # BBOX 检测服务（转给服务器上的九格模型）
        self.bbox_service = self.create_service(
            BBoxDetect, "/fm9g_bbox_detect", self._handle_bbox_detect, callback_group=cb_group
        )
        self.get_logger().info("BBOX 检测服务已启动: /fm9g_bbox_detect")

        # 抓取交互
        self.grasp_cmd_pub = self.create_publisher(String, "/grasp_command", 10)
        self.create_subscription(Bool, "/grasp_result", self._grasp_result_cb, 1, callback_group=cb_group)
        self.grasp_in_progress = False
        self.last_grasp_success = None

        self.log_pub = self.create_publisher(String, "/go2_brain/log", 10)

        # 导航：官方 go2_nav（Nav2）收目标的唯一入口是 navigate_to_pose action。
        # 不传 QoS 参数：Foxy 的 ActionClient 只认默认 QoS（官方 tcp_all.py 也是这样用的）
        nav_action = self.declare_parameter("nav_action", "navigate_to_pose").value
        self._nav_client = ActionClient(self, NavigateToPose, nav_action)

        if start_cli:
            threading.Thread(target=self._command_thread, daemon=True).start()

    def _log(self, text):
        self.get_logger().info(text)
        self.log_pub.publish(String(data=text))

    # ---------- BBOX 检测服务 ----------

    def _handle_bbox_detect(self, request, response):
        try:
            try:
                cv_image = self.bridge.imgmsg_to_cv2(request.image, desired_encoding="bgr8")
            except CvBridgeError as e:
                response.success = False
                response.error_message = f"图像转换失败: {e}"
                return response

            ok, jpeg = cv2.imencode(".jpg", cv_image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                response.success = False
                response.error_message = "图像 JPEG 编码失败"
                return response

            self.get_logger().info(f"执行 BBOX 检测，query: {request.query}")
            result = self._vlm.bbox(jpeg.tobytes(), request.query)
            self.get_logger().info(f"模型原始输出: {result}")

            img_h, img_w = cv_image.shape[:2]
            bbox = parse_bbox_from_text(str(result), img_w, img_h)
            if bbox is not None:
                response.success = True
                response.bbox_xyxy = bbox
                response.error_message = ""
                self.get_logger().info(f"BBOX 检测成功: {bbox}")
            else:
                response.success = False
                response.error_message = f"无法从模型输出中解析 BBOX: {result}"
                self.get_logger().warn(response.error_message)
        except VlmError as e:
            response.success = False
            response.error_message = f"大模型服务器调用失败: {e}"
            self.get_logger().error(response.error_message)
        except Exception as e:
            response.success = False
            response.error_message = f"BBOX 检测异常: {e}"
            self.get_logger().error(f"BBOX 检测服务异常: {e}\n{traceback.format_exc()}")
        return response

    # ---------- 指令解析 ----------

    def resolve_task(self, user_cmd: str):
        prompt = SYSTEM_PROMPT + "\n指令：" + user_cmd
        for attempt in range(1, ROUTE_MAX_ATTEMPTS + 1):
            try:
                txt = self._vlm.route(prompt).strip()
            except VlmError as e:
                self.get_logger().error(f"大模型服务器调用失败（第{attempt}次）: {e}")
                txt = ""
            else:
                self.get_logger().info(f"任务解析(第{attempt}次): {txt}")
            pred = parse_task_json(txt)
            if pred is not None:
                return pred
            if txt:
                self.get_logger().warn(f"第{attempt}次解析失败，输出非合法 JSON: {txt}")
            if attempt < ROUTE_MAX_ATTEMPTS:
                time.sleep(0.5)
        return None

    # ---------- 任务分发（每个任务阻塞到结束或超时）----------

    def dispatch_task(self, pred: dict, user_cmd: str = ""):
        task = pred.get("task")

        if task == "nav":
            try:
                x = float(pred["x"])
                y = float(pred["y"])
                yaw = float(pred["yaw"])
            except (KeyError, TypeError, ValueError):
                self.get_logger().error(f"导航 JSON 缺少/非法 x/y/yaw 字段: {pred}")
                return False
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
                self.get_logger().error(f"导航坐标非有限数: {pred}")
                return False
            return self.navigate(x, y, yaw)

        if task == "grasp":
            if self.grasp_in_progress:
                self.get_logger().warn("抓取任务正在执行中，请稍候...")
                return False
            target = str(pred.get("target", "")).strip()
            if not target:
                self.get_logger().error(f"抓取 JSON 缺少 target 字段: {pred}")
                return False
            return self.grasp(target)

        self.get_logger().warn(f"未知的任务类型: {task} (原文: {user_cmd})")
        return False

    def navigate(self, x, y, yaw):
        """把目标点交给 Nav2，等到它返回结果。True 表示到达。

        队友的导航替换官方 go2_nav 时，只需要改这一个函数。
        """
        if not self._nav_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(f"导航不可用：没有 {self._nav_client.action_name} action（go2_nav 没启动？）")
            return False

        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = self._nav_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.position.z = 0.0
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self._log(f"→ 导航: x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}（最长等 {self._nav_timeout:.0f}s）")

        send_future = self._nav_client.send_goal_async(goal)
        deadline = time.monotonic() + 15.0
        while not send_future.done() and time.monotonic() < deadline and rclpy.ok():
            time.sleep(0.05)
        if not send_future.done():
            self.get_logger().error("导航没有接受目标（15s 内无应答）")
            return False
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Nav2 拒绝了该目标点")
            return False

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + self._nav_timeout
        while not result_future.done() and time.monotonic() < deadline and rclpy.ok():
            time.sleep(0.1)
        if not result_future.done():
            goal_handle.cancel_goal_async()
            self.get_logger().warn(f"导航 {self._nav_timeout:.0f}s 内没结束，已取消")
            return False

        status = result_future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self._log("到达目标点")
            return True
        self.get_logger().warn(f"导航未到达（status={status}）")
        return False

    def grasp(self, target):
        """发抓取指令，等 go2_grasp_node 回结果。"""
        grasp_cmd = f"抓取{target}"
        self.last_grasp_success = None
        self.grasp_in_progress = True
        self.grasp_cmd_pub.publish(String(data=grasp_cmd))
        self._log(f"→ 抓取: {target}（已发 {grasp_cmd}，最长等 {self._grasp_timeout:.0f}s）")

        deadline = time.monotonic() + self._grasp_timeout
        while self.grasp_in_progress and time.monotonic() < deadline and rclpy.ok():
            time.sleep(0.1)
        if self.grasp_in_progress:
            self.grasp_in_progress = False
            self.get_logger().warn(f"抓取 {self._grasp_timeout:.0f}s 内没有返回结果")
            return False
        return bool(self.last_grasp_success)

    def _grasp_result_cb(self, msg: Bool):
        self.last_grasp_success = bool(msg.data)
        self.grasp_in_progress = False
        self._log("抓取成功" if msg.data else "抓取失败")

    def _command_thread(self):
        while rclpy.ok():
            try:
                cmd = input("\n请输入指令: ").strip()
                if not cmd:
                    continue
                pred = self.resolve_task(cmd)
                if pred is None:
                    self.get_logger().warn(f"指令解析失败（已重试 {ROUTE_MAX_ATTEMPTS} 次）: {cmd}")
                    continue
                done = self.dispatch_task(pred, cmd)
                self._log("任务完成" if done else "任务未完成")
            except EOFError:
                self.get_logger().info("标准输入已关闭，停止命令线程")
                rclpy.shutdown()
                break
            except Exception as e:
                self.get_logger().error(f"输入线程错误: {e}\n{traceback.format_exc()}")


def main(args=None):
    rclpy.init(args=args)
    node = Go2BrainNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
