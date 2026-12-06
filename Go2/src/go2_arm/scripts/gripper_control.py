#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立的夹爪控制脚本（ROS2）
用于在teach过程中测试夹爪开合，方便判断teach点是否合适

使用方法：
    python3 gripper_control.py           # 交互式控制
    python3 gripper_control.py --open    # 张开夹爪
    python3 gripper_control.py --close   # 闭合夹爪
    python3 gripper_control.py --width 0.03  # 设置特定宽度(米)
"""
import argparse
import sys
import time
from pathlib import Path

GO_ARM_DIR = Path(__file__).resolve().parent.parent
if str(GO_ARM_DIR) not in sys.path:
    sys.path.insert(0, str(GO_ARM_DIR))

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

from modules import config as rrc


class GripperController(Node):
    """夹爪控制器：发布 /gripper/target（开口宽度，米）。"""

    def __init__(self):
        super().__init__('gripper_controller')
        data = rrc.load()
        grasp = rrc.grasp_settings(data)
        self.GRIPPER_OPEN = grasp["gripper_open_width"]
        self.GRIPPER_CLOSE = grasp["gripper_close_width"]

        self.gripper_pub = self.create_publisher(Float32, '/gripper/target', 10)
        self.get_logger().info("夹爪控制器已初始化")

    def _wait_subscriber(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.gripper_pub.get_subscription_count() < 1:
            time.sleep(0.05)
        return self.gripper_pub.get_subscription_count() >= 1

    def set_width(self, width: float):
        """设置夹爪宽度（米），范围 [0.001, gripper_max_width]。"""
        width = max(0.001, min(0.06, width))
        msg = Float32()
        msg.data = float(width)
        # ROS2 里发一条就退可能没人收到：等匹配并连发几次
        if not self._wait_subscriber():
            self.get_logger().warn("没有 /gripper/target 的订阅者（go2_grasp 未运行？）")
        for _ in range(5):
            self.gripper_pub.publish(msg)
            time.sleep(0.05)
        self.get_logger().info(f"夹爪宽度设置为: {width * 1000:.1f} mm ({width * 100:.2f} cm)")

    def open_gripper(self):
        self.get_logger().info("张开夹爪...")
        self.set_width(self.GRIPPER_OPEN)

    def close_gripper(self):
        self.get_logger().info("闭合夹爪...")
        self.set_width(self.GRIPPER_CLOSE)

    def interactive_mode(self):
        print("\n" + "=" * 60)
        print("夹爪交互式控制")
        print("=" * 60)
        print("命令:")
        print(f"  o / open    - 张开夹爪 ({self.GRIPPER_OPEN * 1000:.0f}mm)")
        print(f"  c / close   - 闭合夹爪 ({self.GRIPPER_CLOSE * 1000:.0f}mm)")
        print("  h / half    - 半开 (30mm)")
        print("  <数字>      - 设置特定宽度 (单位: mm, 例如: 25)")
        print("  q / quit    - 退出")
        print("=" * 60)
        print()

        while rclpy.ok():
            try:
                cmd = input("请输入命令: ").strip().lower()

                if cmd in ['q', 'quit', 'exit']:
                    print("退出夹爪控制")
                    break
                elif cmd in ['o', 'open']:
                    self.open_gripper()
                elif cmd in ['c', 'close']:
                    self.close_gripper()
                elif cmd in ['h', 'half']:
                    self.set_width(0.03)  # 30mm
                else:
                    try:
                        width_mm = float(cmd)
                        if width_mm < 1 or width_mm > 60:
                            print("⚠️  宽度超出范围 [1, 60] mm")
                            continue
                        self.set_width(width_mm / 1000.0)
                    except ValueError:
                        print("⚠️  无效命令，请重新输入")

            except (KeyboardInterrupt, EOFError):
                print("\n退出夹爪控制")
                break


def main(args=None):
    parser = argparse.ArgumentParser(description='夹爪控制脚本')
    parser.add_argument('--open', action='store_true', help='张开夹爪')
    parser.add_argument('--close', action='store_true', help='闭合夹爪')
    parser.add_argument('--width', type=float, help='设置夹爪宽度 (米)')
    parser.add_argument('--interactive', '-i', action='store_true', help='交互式模式')

    parsed = parser.parse_args(args)
    rclpy.init(args=args)
    try:
        controller = GripperController()

        if parsed.open:
            controller.open_gripper()
        elif parsed.close:
            controller.close_gripper()
        elif parsed.width is not None:
            controller.set_width(parsed.width)
        else:
            controller.interactive_mode()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
