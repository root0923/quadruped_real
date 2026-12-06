#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
点云生成和保存脚本（ROS2）
从 wrist RGB-D 相机生成点云并保存为 PLY 格式

按键：s 保存当前点云，q 退出
"""
import os
import sys
import time
import select
import termios
import tty
import threading
from datetime import datetime
from pathlib import Path

GO_ARM_DIR = Path(__file__).resolve().parent.parent
if str(GO_ARM_DIR) not in sys.path:
    sys.path.insert(0, str(GO_ARM_DIR))

import numpy as np
import open3d as o3d
import rclpy
from rclpy.node import Node
from modules.ros2.cvbridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image, CameraInfo

from modules import config as cfg_mod
from modules.ros2.camera import (
    DEFAULT_DEPTH_TOPIC,
    DEFAULT_INFO_TOPIC,
    DEFAULT_RGB_TOPIC,
    depth_to_meters,
    sensor_qos,
)


class PointCloudSaver(Node):
    def __init__(self):
        super().__init__("pointcloud_saver")
        self.bridge = CvBridge()

        # 相机内参
        self.fx = self.fy = self.cx = self.cy = None

        # 图像数据
        self.rgb_image = None
        self.depth_image = None

        self.camera_info_sub = self.create_subscription(
            CameraInfo, DEFAULT_INFO_TOPIC, self.camera_info_callback, sensor_qos())
        self.create_subscription(Image, DEFAULT_RGB_TOPIC, self.rgb_callback, sensor_qos())
        self.create_subscription(Image, DEFAULT_DEPTH_TOPIC, self.depth_callback, sensor_qos())

        # 保存目录
        self.save_dir = cfg_mod.DATA_DIR / "pointclouds"
        os.makedirs(self.save_dir, exist_ok=True)

        self.get_logger().info("点云保存器已启动")
        self.get_logger().info(f"保存目录: {self.save_dir}")
        self.get_logger().info("按 's' 保存当前点云，按 'q' 退出")

    def camera_info_callback(self, msg):
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.destroy_subscription(self.camera_info_sub)
        self.get_logger().info(f"相机内参已获取: fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}")

    def rgb_callback(self, msg):
        try:
            self.rgb_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"RGB 转换错误: {e}")

    def depth_callback(self, msg):
        try:
            self.depth_image = depth_to_meters(self.bridge, msg)
        except CvBridgeError as e:
            self.get_logger().error(f"深度图转换错误: {e}")

    def generate_pointcloud(self):
        if self.rgb_image is None or self.depth_image is None:
            self.get_logger().warn("RGB 或深度图像尚未接收")
            return None

        if None in [self.fx, self.fy, self.cx, self.cy]:
            self.get_logger().warn("相机内参尚未获取")
            return None

        height, width = self.depth_image.shape

        u, v = np.meshgrid(np.arange(width), np.arange(height))
        valid_mask = np.isfinite(self.depth_image) & (self.depth_image > 0) & (self.depth_image < 10.0)

        u_valid = u[valid_mask]
        v_valid = v[valid_mask]
        depth_valid = self.depth_image[valid_mask]

        x = (u_valid - self.cx) * depth_valid / self.fx
        y = (v_valid - self.cy) * depth_valid / self.fy
        z = depth_valid

        points = np.stack([x, y, z], axis=1)

        colors = self.rgb_image[valid_mask]
        colors = colors[:, ::-1].astype(np.float64) / 255.0  # BGR->RGB, 归一化到 [0,1]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        self.get_logger().info(f"生成点云: {len(points)} 个点")
        return pcd

    def save_pointcloud(self):
        pcd = self.generate_pointcloud()
        if pcd is None:
            self.get_logger().warn("点云生成失败")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.save_dir, f"pointcloud_{timestamp}.ply")

        o3d.io.write_point_cloud(filepath, pcd)
        self.get_logger().info(f"✓ 点云已保存: {filepath}")

        import cv2
        rgb_path = os.path.join(self.save_dir, f"rgb_{timestamp}.png")
        depth_path = os.path.join(self.save_dir, f"depth_{timestamp}.png")
        cv2.imwrite(rgb_path, self.rgb_image)

        depth_normalized = cv2.normalize(
            self.depth_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        cv2.imwrite(depth_path, depth_normalized)

        self.get_logger().info(f"✓ RGB 图像已保存: {rgb_path}")
        self.get_logger().info(f"✓ 深度图已保存: {depth_path}")

    def run(self):
        old_attr = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

        try:
            while rclpy.ok():
                if select.select([sys.stdin], [], [], 0)[0]:
                    key = sys.stdin.read(1)

                    if key == 's':
                        self.get_logger().info("正在保存点云...")
                        self.save_pointcloud()
                    elif key == 'q':
                        self.get_logger().info("退出程序")
                        break

                time.sleep(0.1)

        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_attr)


def main(args=None):
    rclpy.init(args=args)
    saver = PointCloudSaver()
    spin = threading.Thread(target=rclpy.spin, args=(saver,), daemon=True)
    spin.start()
    try:
        saver.run()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
