import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from arx5_arm_msg.msg import RobotCmd
from std_msgs.msg import String
import time
import threading
import socket
import json

class ArmControllerNode(Node):
    def __init__(self):
        super().__init__('arm_controller_server')

        self.model_output_pub = self.create_publisher(String, '/model_output', 10)
        self.tcp_ip = "0.0.0.0"
        self.tcp_port = 8081
        self.tcp_running = True

        self.is_moving = False
        self.lock = threading.Lock()

        self.server_thread = threading.Thread(target=self.tcp_server_loop, daemon=True)
        self.server_thread.start()

        self.get_logger().info(f'机械臂服务端已启动，正在监听端口: {self.tcp_port} ...')

    def tcp_server_loop(self):
        while rclpy.ok() and self.tcp_running:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    s.bind((self.tcp_ip, self.tcp_port))
                    s.listen(1)

                    s.settimeout(1.0)

                    while rclpy.ok() and self.tcp_running:
                        try:
                            conn, addr = s.accept()
                            with conn:
                                self.get_logger().info(f"客户端已连接: {addr}")
                                data = conn.recv(1024)
                                if not data: continue

                                msg = data.decode('utf-8').strip()
                                self.get_logger().info(f"收到指令: {msg}")

                                if "grasp" in msg or "抓" in msg:
                                    self.model_output_pub.publish(String(data="grasp"))
                                else:
                                    self.get_logger().warn(f"未知指令: {msg}")

                        except socket.timeout:
                            continue
                        except Exception as e:
                            self.get_logger().error(f"连接处理错误: {e}")
                            break

            except OSError as e:
                self.get_logger().error(f"端口 {self.tcp_port} 绑定失败或被占用: {e}")
                time.sleep(2)
            except Exception as e:
                self.get_logger().error(f"TCP 服务严重错误: {e}")
                time.sleep(2)

def main():
    rclpy.init()
    node = ArmControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("正在关闭节点...")
    finally:
        node.tcp_running = False
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
