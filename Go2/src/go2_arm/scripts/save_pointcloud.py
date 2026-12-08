#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
点云保存脚本（ROS2，本节点自对齐模式）
驱动 4.51.1 的两条"现成"路在本机都不可用（2026-12-08 USB3 实测）：
  - pointcloud.enable:=true 的 /camera/depth/color/points 依旧静默不出数据（30s 0 帧）；
  - aligned_depth_to_color 与原始深度逐像素完全相同（假对齐），camera_info 却是
    彩色内参——拿它配彩色内参生成点云是错的；
  - TF 的 depth→color 外参可正常查询（t≈[0.0148, 0.0004, 0.0010] m）。
故自己生成，算法与驱动点云相同：
    原始深度(/camera/depth/image_rect_raw) --深度内参反投影--> 3D(深度光学系)
    --TF 外参变换--> 彩色光学系 --彩色内参投影--> 采样 RGB
USB3 下深度 848x480@30、彩色 640x480@30：深度 FOV 更宽，投出彩色画面的点丢弃。

按键：s 保存当前点云，q 退出
"""
import json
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
import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from sensor_msgs.msg import Image, CameraInfo

from modules import config as cfg_mod
from modules.ros2.camera import (
    DEFAULT_RAW_DEPTH_TOPIC, DEFAULT_RAW_INFO_TOPIC,
    DEFAULT_RGB_TOPIC, DEFAULT_INFO_TOPIC,
)

DEPTH_OPTICAL_FRAME = "camera_depth_optical_frame"
COLOR_OPTICAL_FRAME = "camera_color_optical_frame"
Z_MIN, Z_MAX = 0.05, 10.0


def quat_to_rot(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class PointCloudSaver(Node):
    def __init__(self):
        super().__init__("pointcloud_saver")
        from modules.ros2.cvbridge import CvBridge
        self.bridge = CvBridge()

        # 最新一帧数据（QoS 10 = RELIABLE，实测每流 ~10Hz 稳定送达）
        self.depth_msg = None
        self.depth_info = None
        self.rgb_image = None
        self.color_info = None
        self.create_subscription(Image, DEFAULT_RAW_DEPTH_TOPIC, self.depth_callback, 10)
        self.create_subscription(CameraInfo, DEFAULT_RAW_INFO_TOPIC, self.depth_info_callback, 10)
        self.create_subscription(Image, DEFAULT_RGB_TOPIC, self.rgb_callback, 10)
        self.create_subscription(CameraInfo, DEFAULT_INFO_TOPIC, self.color_info_callback, 10)

        # 外参：驱动发布的静态 TF（depth 光学系 → color 光学系）
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.T_dc = None

        self.save_dir = cfg_mod.DATA_DIR / "pointclouds"
        os.makedirs(self.save_dir, exist_ok=True)

        self.get_logger().info("点云保存器已启动（自对齐模式：原始深度+TF外参）")
        self.get_logger().info(f"保存目录: {self.save_dir}")
        self.get_logger().info("按 's' 保存当前点云，按 'q' 退出")

    @staticmethod
    def _stamp_of(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def depth_callback(self, msg):
        self.depth_msg = msg

    def depth_info_callback(self, msg):
        self.depth_info = msg

    def rgb_callback(self, msg):
        try:
            self.rgb_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.rgb_stamp = self._stamp_of(msg)
        except Exception as e:
            self.get_logger().error(f"RGB 转换错误: {e}")

    def color_info_callback(self, msg):
        self.color_info = msg

    def get_extrinsic(self):
        """depth 光学系 → color 光学系 的 4x4 变换（静态 TF，取一次缓存）"""
        if self.T_dc is not None:
            return self.T_dc
        tr = self.tf_buffer.lookup_transform(
            COLOR_OPTICAL_FRAME, DEPTH_OPTICAL_FRAME,
            rclpy.time.Time(), timeout=rclpy.duration.Duration(seconds=5.0))
        t = tr.transform.translation
        q = tr.transform.rotation
        T = np.eye(4)
        T[:3, :3] = quat_to_rot(q.x, q.y, q.z, q.w)
        T[:3, 3] = [t.x, t.y, t.z]
        self.T_dc = T
        self.get_logger().info(f"外参已获取 t=[{t.x:.4f}, {t.y:.4f}, {t.z:.4f}]")
        return T

    def build_cloud(self):
        """→ (N,3) xyz（彩色光学系, 米）+ (N,3) rgb"""
        d = self.depth_msg
        Z = np.frombuffer(bytes(d.data), np.uint16).reshape(d.height, d.width).astype(np.float32) * 1e-3
        vv_pix, uu_pix = np.nonzero((Z > Z_MIN) & (Z < Z_MAX))
        Zv = Z[vv_pix, uu_pix]

        k = self.depth_info.k
        fx, fy, cx, cy = k[0], k[4], k[2], k[5]
        pts_d = np.stack([(uu_pix - cx) / fx * Zv,
                          (vv_pix - cy) / fy * Zv,
                          Zv], axis=1)

        T = self.get_extrinsic()
        pts_c = pts_d @ T[:3, :3].T + T[:3, 3]

        kc = self.color_info.k
        fcx, fcy, ccx, ccy = kc[0], kc[4], kc[2], kc[5]
        zs = pts_c[:, 2]
        uu = np.round(pts_c[:, 0] / zs * fcx + ccx).astype(np.int32)
        vv = np.round(pts_c[:, 1] / zs * fcy + ccy).astype(np.int32)
        h, w = self.rgb_image.shape[:2]
        ok = (zs > Z_MIN) & (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)

        rgb = self.rgb_image[vv[ok], uu[ok], ::-1]  # BGR→RGB
        return pts_c[ok], np.ascontiguousarray(rgb).astype(np.uint8)

    def save_ply(self, path: Path, xyz: np.ndarray, rgb: np.ndarray):
        n = len(xyz)
        header = ("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {n}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                  "end_header\n")
        data = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("r", "u1"), ("g", "u1"), ("b", "u1")])
        data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        data["r"], data["g"], data["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        with path.open("wb") as f:
            f.write(header.encode("ascii"))
            f.write(data.tobytes())

    def save_pointcloud(self):
        missing = []
        if self.depth_msg is None: missing.append("深度图")
        if self.depth_info is None: missing.append("深度内参")
        if self.rgb_image is None: missing.append("RGB")
        if self.color_info is None: missing.append("彩色内参")
        if missing:
            self.get_logger().warn(f"数据不全，缺少: {', '.join(missing)}")
            return

        try:
            xyz, rgb = self.build_cloud()
        except Exception as e:
            self.get_logger().error(f"生成点云失败: {e}")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ply_path = self.save_dir / f"pointcloud_{timestamp}.ply"
        self.save_ply(ply_path, xyz, rgb)
        self.get_logger().info(f"✓ 点云已保存: {ply_path} ({len(xyz)} 点)")

        import cv2
        rgb_path = self.save_dir / f"rgb_{timestamp}.png"
        cv2.imwrite(str(rgb_path), self.rgb_image)
        self.get_logger().info(f"✓ RGB 图像已保存: {rgb_path}")

        if self.depth_msg.encoding in ("16UC1", "mono16"):
            raw = np.frombuffer(bytes(self.depth_msg.data), np.uint16).reshape(
                self.depth_msg.height, self.depth_msg.width)
            cv2.imwrite(str(self.save_dir / f"depth_{timestamp}.png"), raw)  # 16bit 毫米真值
            self.get_logger().info("✓ 深度图已保存 (16bit mm)")

        meta = dict(
            timestamp=timestamp,
            mode="self_align_raw_depth",
            frame=COLOR_OPTICAL_FRAME,
            depth=dict(
                frame=DEPTH_OPTICAL_FRAME,
                w=self.depth_msg.width, h=self.depth_msg.height,
                fx=self.depth_info.k[0], fy=self.depth_info.k[4],
                cx=self.depth_info.k[2], cy=self.depth_info.k[5],
                stamp=self._stamp_of(self.depth_msg)),
            color=dict(
                frame=COLOR_OPTICAL_FRAME,
                w=self.color_info.width, h=self.color_info.height,
                fx=self.color_info.k[0], fy=self.color_info.k[4],
                cx=self.color_info.k[2], cy=self.color_info.k[5],
                stamp=getattr(self, "rgb_stamp", None),
                image=dict(w=self.rgb_image.shape[1], h=self.rgb_image.shape[0])),
            extrinsic=dict(R=self.T_dc[:3, :3].tolist(), t=self.T_dc[:3, 3].tolist())
            if self.T_dc is not None else None,
            valid=len(xyz),
        )
        meta_path = self.save_dir / f"intrinsics_{timestamp}.json"
        with meta_path.open("w") as f:
            json.dump(meta, f, indent=1, ensure_ascii=False)
        self.get_logger().info(f"✓ 内参/外参已保存: {meta_path}")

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
