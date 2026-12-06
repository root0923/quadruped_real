
import json
import math
import socket
import threading
import time
from collections import deque

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import String

class TcpBridgeNode(Node):

    NAV_PORT = 8080
    ARM_PORT = 8081
    GRASP_TRIGGER_TOPIC = '/model_output'
    DRAIN_PERIOD = 0.05

    def __init__(self):
        super().__init__('tcp_all_bridge')

        self._nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self._model_pub = self.create_publisher(String, self.GRASP_TRIGGER_TOPIC, 10)

        self._nav_queue = deque()
        self._grasp_queue = deque()

        self._drain_timer = self.create_timer(self.DRAIN_PERIOD, self._drain_commands)

        self._goal_handle = None
        self._generation = 0

        self._running = True
        self._threads = [
            threading.Thread(
                target=self._tcp_server_loop,
                args=(self.NAV_PORT, self._handle_nav_message, '导航'),
                daemon=True),
            threading.Thread(
                target=self._tcp_server_loop,
                args=(self.ARM_PORT, self._handle_arm_message, '机械臂'),
                daemon=True),
        ]
        for t in self._threads:
            t.start()

        self.get_logger().info(
            f'节点已启动，TCP 监听 {self.NAV_PORT}(导航) / {self.ARM_PORT}(机械臂)')

    def _drain_commands(self):
        while self._nav_queue:
            x, y, yaw = self._nav_queue.popleft()
            self._start_navigation(x, y, yaw)

        while self._grasp_queue:
            self._grasp_queue.popleft()
            self._model_pub.publish(String(data='grasp'))
            self.get_logger().info(
                f'已发布 {self.GRASP_TRIGGER_TOPIC}: grasp')

    def _start_navigation(self, x, y, yaw):
        if not self._nav_client.server_is_ready():
            self.get_logger().error('Nav2 Action Server 未连接，无法执行指令')
            return

        if self._goal_handle is not None:
            self.get_logger().warn('检测到新指令，取消旧任务并执行新任务')
            self._goal_handle.cancel_goal_async()
            self._goal_handle = None

        self._generation += 1
        generation = self._generation

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.position.z = 0.0

        goal_msg.pose.pose.orientation.x = 0.0
        goal_msg.pose.pose.orientation.y = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.get_logger().info(f'发送目标点 -> x:{x:.2f} y:{y:.2f} yaw:{yaw:.2f}')

        send_future = self._nav_client.send_goal_async(goal_msg)
        send_future.add_done_callback(
            lambda future: self._on_goal_response(future, generation, x, y))

    def _on_goal_response(self, future, generation, x, y):
        if generation != self._generation:
            return

        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Nav2 拒绝了该目标点！')
            self._goal_handle = None
            return

        self._goal_handle = goal_handle
        self.get_logger().info(f'Nav2 已接受目标点 -> x:{x:.2f} y:{y:.2f}')

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda result: self._on_result(result, generation))

    def _on_result(self, future, generation):
        if generation != self._generation:
            self.get_logger().info('忽略被覆盖任务的返回结果')
            return

        self._goal_handle = None
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info('到达目标点')
        else:
            self.get_logger().warn(f'导航异常/被取消/中止 (status={status})')

    def _tcp_server_loop(self, port, handler, label):
        while self._running and rclpy.ok():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
                    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    srv.bind(('0.0.0.0', port))
                    srv.listen(3)
                    srv.settimeout(0.5)
                    self.get_logger().info(f'[{label}] TCP 服务已监听端口 {port}')

                    while self._running and rclpy.ok():
                        try:
                            conn, addr = srv.accept()
                        except socket.timeout:
                            continue
                        except OSError as e:
                            if self._running:
                                self.get_logger().warn(f'[{label}] accept 失败: {e}')
                            break

                        with conn:
                            self.get_logger().info(f'[{label}] 客户端已连接: {addr}')
                            msg = self._recv_message(conn)
                            if not msg:
                                continue
                            self.get_logger().info(f'[{label}] 收到数据: {msg}')
                            try:
                                handler(msg)
                            except Exception as e:
                                self.get_logger().error(f'[{label}] 处理失败: {e}')

            except OSError as e:
                self.get_logger().error(f'[{label}] 端口 {port} 绑定失败或被占用: {e}')
                time.sleep(2.0)
            except Exception as e:
                self.get_logger().error(f'[{label}] TCP 服务异常: {e}')
                time.sleep(2.0)

    @staticmethod
    def _recv_message(conn, idle_timeout=0.5, max_bytes=65536):
        conn.settimeout(idle_timeout)
        chunks = []
        total = 0
        while total < max_bytes:
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                break
            except OSError:
                break
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        return b''.join(chunks).decode('utf-8', errors='replace').strip()

    def _handle_nav_message(self, msg):
        try:
            payload = json.loads(msg)
            x = float(payload['x'])
            y = float(payload['y'])
            yaw = float(payload.get('yaw', 0.0))
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().error(f'JSON 解析失败: {e} (原始数据: {msg})')
            return

        self.get_logger().info(f'解析成功: 目标 ({x:.2f}, {y:.2f}), 偏航 {yaw:.2f}')
        self._nav_queue.append((x, y, yaw))

    def _handle_arm_message(self, msg):
        if 'grasp' in msg or '抓' in msg:
            self._grasp_queue.append(True)
        else:
            self.get_logger().warn(f'未知指令: {msg}')

    def stop(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=2.0)

def main(args=None):
    rclpy.init(args=args)
    node = TcpBridgeNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info('正在关闭节点...')
    finally:
        node.stop()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
