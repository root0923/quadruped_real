#!/usr/bin/env python3
"""真机随机位姿数据采集节点（ROS2，collect_flashlight_auto.py 的真机版）。

在 Home 位附近随机采样末端位姿（xyz + rpy 偏移），每个位姿停稳后拍 1 张腕部
相机图像。只采图不标注：产出 images/*.jpg + metadata.json（记录每个位姿的目
标值、实际到位值），目录结构对齐 convert_multi_to_jiuge_bbox_format.py 期待
的 <dataset_name>/session_*/images/，人工 YOLO 标注后直接可转九格训练格式。

用法（NX 上，先 source ROS 环境，控制链路用 real_arm.launch.py 拉起）：
    cd ~/jezetek/Go2/src/go2_arm
    python3 scripts/collect_random_pose.py --object 烟雾弹 --total 50

    # 复现同一批随机位姿
    python3 scripts/collect_random_pose.py --seed 42

注意：
  - 移动走脚本侧慢速插值（--speed 米/秒，中间点按固定节奏下发，官方插值节点平滑跟踪），
    官方链路自带的 0.15 m/s 限速对近距采集来说太快，不用它。
  - 每个位姿到位后固定静止 --settle 秒再拍照，保证采集节奏均匀。
  - 采集全程别触发视觉抓取（go2_brain / go2_grasp 发抓取指令会抢占 /arm/target_pose）。
  - 随机偏移有安全下限 --z-min（法兰最低高度）、--x-min（基座轴线，实测 x<0 指令会被控制器
    裁剪在 x≈0 边界上停住，造成 4~5cm 未到位），越界自动夹回可达区。
  - 位姿离目标超过 --stuck-dist（臂被卡住/不动）连续 3 次会中止采集并回 Home；Ctrl+C 同样安全回 Home。
"""
import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

GO_ARM_DIR = Path(__file__).resolve().parent.parent
if str(GO_ARM_DIR) not in sys.path:
    sys.path.insert(0, str(GO_ARM_DIR))

import cv2
import numpy as np
import rclpy
from modules import config as cfg_mod
from modules.ros2 import poses
from modules.ros2.arx_link import ArxLink
from modules.ros2.camera import DEFAULT_RGB_TOPIC, sensor_qos
from modules.ros2.cvbridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


def log(message):
    print("[collect_random_pose] " + str(message), flush=True)


class CameraStale(RuntimeError):
    """相机流中断（长时间没有新帧）。"""


class RandomPoseCollector(Node):
    def __init__(self, args):
        super().__init__("collect_random_pose")
        self.object_name = args.object
        self.total = args.total
        self.z_min = args.z_min
        self.x_min = args.x_min
        self.speed = args.speed
        self.rot_speed = args.rot_speed
        self.settle = args.settle
        self.stuck_dist = args.stuck_dist
        self.rng = np.random.default_rng(args.seed)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = Path(args.save_dir) / f"session_{timestamp}"
        self.images_dir = self.save_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

        cfg_data = cfg_mod.load()
        self.home_xyzrpy = cfg_mod.home_pose(cfg_data)
        self.pos_range = args.pos_range
        self.rot_range = args.rot_range

        self.bridge = CvBridge()
        self.latest_image = None
        self.last_frame_time = time.monotonic()
        self.image_sub = self.create_subscription(
            Image, args.rgb_topic, self._on_rgb, sensor_qos())
        self.arm = ArxLink(self)

        self.metadata = {
            "dataset_name": args.dataset_name,
            "target_object": self.object_name,
            "camera": args.rgb_topic,
            "collection_date": timestamp,
            "collection_mode": "real_random_pose",
            "random_seed": args.seed,
            "total_planned_images": self.total,
            "home_pose": dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), self.home_xyzrpy)),
            "pos_range_m": self.pos_range,
            "rot_range_rad": self.rot_range,
            "z_min_m": self.z_min,
            "images": [],
        }
        log(f"保存目录: {self.save_dir}")
        log(f"Home 位: {np.round(self.home_xyzrpy, 4).tolist()}")

    def _on_rgb(self, msg):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            self.last_frame_time = time.monotonic()
        except Exception as exc:
            log(f"图像转换失败: {exc}")

    def wait_fresh_frame(self, timeout=10.0):
        """确认拿到的是最近 1 秒内的新帧；等不到说明相机流断了，中止采集。

        （上次采集中 RealSense 断流，脚本不知情把同一帧存了 29 张。）
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() - self.last_frame_time > 1.0:
            if time.monotonic() > deadline:
                raise CameraStale(f"{timeout} 秒没收到新帧，相机流中断")
            time.sleep(0.1)

    def wait_for_image(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while self.latest_image is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"收不到相机图像（{DEFAULT_RGB_TOPIC}，相机节点未运行？）")
            time.sleep(0.05)

    def sample_pose(self, index):
        d = self.rng.uniform(-self.pos_range, self.pos_range, size=3)
        dr = self.rng.uniform(-self.rot_range, self.rot_range, size=3)
        xyzrpy = np.array(self.home_xyzrpy, dtype=np.float64)
        xyzrpy[:3] += d
        xyzrpy[0] = max(xyzrpy[0], self.x_min)
        xyzrpy[2] = max(xyzrpy[2], self.z_min)
        xyzrpy[3:] += dr
        return xyzrpy, d, dr

    def move_slowly(self, T_target):
        """从当前实测位姿到目标的慢速匀速移动（时间引线流式下发）。

        官方插值节点对每个目标点做梯形加减速，小步逐点下发会一段段减速停靠（发得越密越卡）。
        这里命令点始终沿路径超前当前时刻 --lookahead 秒（姿态差按 2π 取最短、逐分量插值，
        与官方插值节点的处理一致），插值节点追的是匀速前移的目标，全程不进刹车段，
        直到终点才自然减速停靠。末端速度约 --speed（姿态 --rot-speed）。
        到位确认（不确认也继续，按实际位姿采集）后固定静止 --settle 秒统一节奏。
        """
        start = poses.matrix_to_xyzrpy(self.arm.pose())
        target = poses.matrix_to_xyzrpy(T_target)
        dpos = target[:3] - start[:3]
        drot = (target[3:] - start[3:] + np.pi) % (2 * np.pi) - np.pi
        duration = max(float(np.linalg.norm(dpos)) / self.speed,
                       float(np.max(np.abs(drot))) / self.rot_speed)
        interval, lookahead = 0.1, 0.8
        if duration < 1e-6:
            self.arm.move_to(T_target)
        else:
            t0 = time.monotonic()
            while True:
                elapsed = time.monotonic() - t0
                if elapsed >= duration:
                    break
                k = min(elapsed + lookahead, duration) / duration
                xyzrpy = np.concatenate([start[:3] + k * dpos, start[3:] + k * drot])
                self.arm.move_to(poses.xyzrpy_to_matrix(xyzrpy))
                time.sleep(interval)
        self.arm.move_to(T_target)
        reached = self.arm.wait_until(T_target, tol=0.015, timeout=8.0, resend=True)
        time.sleep(self.settle)
        return reached

    def capture_one(self, index):
        target, d, dr = self.sample_pose(index)
        T = poses.xyzrpy_to_matrix(target)
        log(f"[{index}/{self.total}] 目标位姿 {np.round(target, 3).tolist()} "
            f"偏移 {np.round(np.concatenate([d, dr]), 3).tolist()}")

        reached = self.move_slowly(T)
        if not reached:
            log("  警告: 未到位，仍按当前实际位姿采集")

        self.wait_fresh_frame()
        actual = poses.matrix_to_xyzrpy(self.arm.pose())
        delta_pos = float(np.linalg.norm(actual[:3] - target[:3]))
        delta_rot = float(np.max(np.abs(
            (actual[3:] - target[3:] + np.pi) % (2 * np.pi) - np.pi)))
        image = self.latest_image
        filename = f"img_{index:06d}.jpg"
        cv2.imwrite(str(self.images_dir / filename), image)

        self.metadata["images"].append({
            "id": str(index),
            "filename": filename,
            "timestamp": datetime.now().isoformat(),
            "width": image.shape[1],
            "height": image.shape[0],
            "pose_target": dict(zip(("x", "y", "z", "roll", "pitch", "yaw"),
                                    np.round(target, 6).tolist())),
            "offsets": dict(zip(("dx", "dy", "dz", "droll", "dpitch", "dyaw"),
                                np.round(np.concatenate([d, dr]), 4).tolist())),
            "pose_actual": dict(zip(("x", "y", "z", "roll", "pitch", "yaw"),
                                    np.round(actual, 6).tolist())),
            "delta_pos_m": round(delta_pos, 4),
            "delta_rot_rad": round(delta_rot, 4),
            "reached": bool(reached),
        })
        log(f"  已保存 {filename}{'（差 %.1fcm 未到位）' % (delta_pos * 100) if not reached else ''}，"
            f"进度 {index}/{self.total}")
        return delta_pos

    def go_home(self):
        T = poses.xyzrpy_to_matrix(self.home_xyzrpy)
        self.move_slowly(T)
        log("已回 Home")

    def save_metadata(self):
        path = self.save_dir / "metadata.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        log(f"元数据已保存: {path}")

    def run(self):
        self.arm.status()  # 控制器没起会在这里报错
        self.wait_for_image()
        self.arm.set_gripper_width(0.06)  # 全程张开夹爪
        log(">>> 移动到 Home 点...")
        self.go_home()
        time.sleep(1.0)

        stuck_in_a_row = 0
        collected = 0
        try:
            for index in range(1, self.total + 1):
                delta_pos = self.capture_one(index)
                collected += 1
                stuck_in_a_row = 0 if delta_pos <= self.stuck_dist else stuck_in_a_row + 1
                if stuck_in_a_row >= 3:
                    log(f"连续 3 个位姿偏离目标超过 {self.stuck_dist} m（臂卡住？），中止采集")
                    break
        except KeyboardInterrupt:
            log("用户中断")
        except CameraStale as exc:
            log(f"中止采集: {exc}")
        finally:
            self.save_metadata()
            try:
                log(">>> 返回 Home 点...")
                self.go_home()
            except Exception as exc:
                log(f"警告: 回 Home 失败: {exc}")
            log(f"采集结束: 共 {collected} 张，保存于 {self.save_dir}")


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--object", default="烟雾弹", help="目标物体名（写进 metadata）")
    parser.add_argument("--dataset-name", default="smoke_dataset",
                        help="数据集目录名（须与 convert_multi_to_jiuge_bbox_format.py 的 OBJECT_CONFIGS 一致）")
    parser.add_argument("--total", type=int, default=50, help="采集图像总数")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（复现同一批位姿）")
    parser.add_argument("--pos-range", type=float, default=0.06, help="xyz 偏移幅值（米，±对称）")
    parser.add_argument("--rot-range", type=float, default=0.12, help="rpy 偏移幅值（弧度，±对称）")
    parser.add_argument("--z-min", type=float, default=0.05, help="法兰 z 安全下限（米）")
    parser.add_argument("--x-min", type=float, default=0.01, help="法兰 x 下限（米），基座轴线在 x≈0")
    parser.add_argument("--speed", type=float, default=0.04, help="末端移动速度（米/秒）")
    parser.add_argument("--rot-speed", type=float, default=0.16, help="姿态旋转速度（弧度/秒）")
    parser.add_argument("--settle", type=float, default=1.0, help="每个位姿到位后的静止时间（秒）")
    parser.add_argument("--stuck-dist", type=float, default=0.05, help="偏差超过此值算臂被卡住（米）")
    parser.add_argument("--rgb-topic", default=DEFAULT_RGB_TOPIC, help="腕部相机 RGB 话题")
    parser.add_argument("--save-dir", default=str(cfg_mod.DATA_DIR / "smoke_dataset"),
                        help="数据集根目录（默认真机 data/go_arm/smoke_dataset）")
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = RandomPoseCollector(parsed)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    try:
        node.run()
    except (RuntimeError, ValueError) as exc:
        log(f"采集失败: {exc}")
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
