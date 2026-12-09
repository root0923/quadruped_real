#!/usr/bin/env python3
"""真机拖动示教节点（ROS2）。

流程：
  1. 等相机与 /arm_status → 回 Home
  2. Home 位拍照 → /fm9g_bbox_detect → 点云 → 预测位姿 T_predict（icp 或 geometric）
  3. 切重力补偿（mode=3），手拖臂到目标抓取位姿，松手回车
  4. DragTeach 静止采样 → 测夹爪 → 计算 T_correction = inv(T_predict) @ T_taught → 存盘
  5. 切回位置保持（mode=5）

用法：
    ros2 run go2_arm drag_teach_node.py --object 烟雾弹 --method geometric

前提：官方 X5Controller 和插值节点（一键：scripts/start_debug_chain.sh；本节点的指令经 /arm_cmd_li，由插值节点限速）、
腕部相机、/fm9g_bbox_detect 服务（go2_brain）。不要同时开官方 visual_grasp、go2_grasp、real_arm.launch.py。
第一次切重力补偿时用手托着臂。
"""
import argparse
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
from modules.ros2.cvbridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from go2_arm.srv import BBoxDetect
from modules import config as cfg_mod
from modules.arm.drag_teach import DragTeach, paths_for_method
from modules.geometric.axis_grasp import estimate_flashlight_grasp_pose
from modules.pointcloud_extractor import create_mask_from_bbox
from modules.pose_estimate import (
    DEFAULT_ICP_VOXEL_SIZE,
    CameraIntrinsics,
    estimate_grasp_pose_from_bbox,
    estimate_grasp_pose_icp,
    load_and_preprocess_template,
    mask_to_pointcloud,
    preprocess_cloud,
)
from modules.ros2 import poses
from modules.ros2.arx_link import ArxLink, BACKEND_INTERPOLATED
from modules.ros2.camera import (
    DEFAULT_INFO_TOPIC,
    DEFAULT_RAW_DEPTH_TOPIC,
    DEFAULT_RAW_INFO_TOPIC,
    DEFAULT_RGB_TOPIC,
    DepthSelfAligner,
    depth_to_meters,
    sensor_qos,
)


def log(message):
    print("[drag_teach_node] " + str(message), flush=True)


class _TeachArmAdapter:
    """给 DragTeach 用的最小适配：调夹爪时在重力补偿模式下立即下发，不退出拖动状态。"""

    def __init__(self, link: ArxLink):
        self._link = link

    def pose(self):
        return self._link.pose(timeout=2.0)

    def set_gripper_width(self, width):
        self._link.set_gripper_width(width)
        self._link.gravity_compensation()


class DragTeachNode(Node):
    def __init__(self, object_name, method, cfg_data=None):
        super().__init__("drag_teach_node")
        self.object_name = object_name
        self.method = method
        self.bridge = CvBridge()

        data = cfg_data if cfg_data is not None else cfg_mod.load()
        self._arm_cfg = cfg_mod.arm_settings(data)
        self._grasp = cfg_mod.grasp_settings(data)
        self._teach_cfg = cfg_mod.teach_settings(data)
        self._home_pose = cfg_mod.home_pose(data)
        self._t_flange_cam = cfg_mod.flange_cam_transform(data)

        if object_name not in self._grasp["object_queries"]:
            raise ValueError(
                "未知物体 %r，可选：%s" % (object_name, "、".join(sorted(self._grasp["object_queries"])))
            )
        if method == "geometric" and object_name not in self._grasp["geometric_objects"]:
            raise ValueError(f"{object_name} 不在几何法物体列表里")
        if method != "geometric" and object_name not in self._grasp["icp_corrections"]:
            raise ValueError(f"{object_name} 不在 ICP 物体列表里")

        rgb_topic = self.declare_parameter("rgb_topic", DEFAULT_RGB_TOPIC).value
        depth_topic = self.declare_parameter("depth_topic", DEFAULT_RAW_DEPTH_TOPIC).value
        info_topic = self.declare_parameter("camera_info_topic", DEFAULT_INFO_TOPIC).value
        depth_info_topic = self.declare_parameter("depth_camera_info_topic", DEFAULT_RAW_INFO_TOPIC).value

        self.rgb_image = None
        self.depth_image = None
        self.intrinsics = None
        self._raw_depth_m = None   # 原始深度（depth 光学几何），不做假对齐订阅
        self._depth_k = None       # (fx,fy,cx,cy) 深度内参
        self._color_hw = None      # 彩色图 (H,W)，aligned 深度输出成这个分辨率
        self._aligner = DepthSelfAligner(self, log=log)
        self.create_subscription(Image, rgb_topic, self._on_rgb, sensor_qos())
        self.create_subscription(Image, depth_topic, self._on_depth, sensor_qos())
        self.create_subscription(CameraInfo, info_topic, self._on_info, 10)
        self.create_subscription(CameraInfo, depth_info_topic, self._on_depth_info, 10)

        self.arm = ArxLink(
            self,
            gripper_max_width=self._arm_cfg["gripper_max_width"],
            gripper_open_cmd=self._arm_cfg["gripper_open_cmd"],
            gripper_close_cmd=self._arm_cfg["gripper_close_cmd"],
            backend=BACKEND_INTERPOLATED,
        )
        self.bbox_client = self.create_client(BBoxDetect, "/fm9g_bbox_detect")

        corrections, records_root = paths_for_method(method, self._grasp)
        self.teacher = DragTeach(
            arm=_TeachArmAdapter(self.arm),
            corrections=corrections,
            records_root=records_root,
            gripper={"gripper_max_width": self._arm_cfg["gripper_max_width"]},
            teach=self._teach_cfg,
            log=log,
            method=method,
        )

    def _on_rgb(self, msg):
        self.rgb_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def _on_depth(self, msg):
        self._raw_depth_m = depth_to_meters(self.bridge, msg)
        self._maybe_align()

    def _on_info(self, msg):
        if self.intrinsics is None:
            self.intrinsics = CameraIntrinsics.from_camera_info(msg)
            self._color_hw = (msg.height, msg.width)
            log(f"彩色内参 fx={self.intrinsics.fx:.1f}")
            self._maybe_align()

    def _on_depth_info(self, msg):
        if self._depth_k is None:
            k = msg.k
            self._depth_k = (k[0], k[4], k[2], k[5])
            self._maybe_align()

    def _maybe_align(self):
        """原始深度 + 两套内参齐了就重投影成真 aligned 深度（彩色几何）。"""
        if self._raw_depth_m is None or self._depth_k is None or self.intrinsics is None:
            return
        k = self.intrinsics
        self.depth_image = self._aligner.align(
            self._raw_depth_m, self._depth_k, (k.fx, k.fy, k.cx, k.cy), self._color_hw
        )

    def _wait(self, predicate, what, timeout=30.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise RuntimeError(f"等待 {what} 超时")
            time.sleep(0.05)

    def wait_ready(self, timeout=30.0):
        log("等待相机数据与 /arm_status ...")
        self._wait(
            lambda: self.rgb_image is not None and self.depth_image is not None and self.intrinsics is not None,
            "相机数据",
            timeout=timeout,
        )
        self.arm.status(timeout=timeout)
        log("相机与机械臂反馈已就绪")

    def move_to_home(self):
        T_home = poses.xyzrpy_to_matrix(self._home_pose)
        self.arm.set_gripper_width(self._grasp["gripper_open_width"])
        self.arm.move_to(T_home)
        log("已发 Home 目标，等待到位...")
        if not self.arm.wait_until(T_home, tol=0.03, timeout=30.0, resend=True):
            raise RuntimeError("30 秒内未到 Home（检查 X5Controller 是否在运行）")
        log("已到 Home，等待稳定 2s")
        time.sleep(2.0)

    def call_bbox(self, query):
        if not self.bbox_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("/fm9g_bbox_detect 服务不可用（go2_brain 未运行？）")
        request = BBoxDetect.Request()
        request.image = self.bridge.cv2_to_imgmsg(self.rgb_image, encoding="bgr8")
        request.query = query
        future = self.bbox_client.call_async(request)
        self._wait(lambda: future.done(), "BBOX 检测结果", timeout=60.0)
        response = future.result()
        if not response.success:
            raise RuntimeError(f"BBOX 检测失败: {response.error_message}")
        bbox = list(response.bbox_xyxy)
        log(f"BBOX: {bbox}")
        return bbox

    def estimate_predict_pose(self):
        """Home 位拍照 → 检测 → 预测位姿（方舟坐标系 4×4）。"""
        query, _ = cfg_mod.get_query_for_object(f"抓取{self.object_name}")
        rgb = self.rgb_image.copy()
        depth = self.depth_image.copy()
        T_base_flange = self.arm.pose(timeout=2.0)

        bbox = self.call_bbox(query)
        h, w = rgb.shape[:2]
        expand = 20
        bbox = [
            max(int(bbox[0]) - expand, 0),
            max(int(bbox[1]) - expand, 0),
            min(int(bbox[2]) + expand, w - 1),
            min(int(bbox[3]) + expand, h - 1),
        ]
        log(f"BBOX（扩张 {expand}px 后）: {bbox}")
        vis = rgb.copy()
        cv2.rectangle(vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        cv2.imwrite(str(self.debug_dir / "00_rgb.png"), rgb)
        cv2.imwrite(str(self.debug_dir / "00_rgb_bbox.png"), vis)
        mask = create_mask_from_bbox(bbox, rgb.shape[:2])
        template_path = self._grasp["templates"][self.object_name]

        if self.method == "geometric":
            voxel_leaf = self._grasp["voxel_leaf_size"]
            cloud_cam = mask_to_pointcloud(mask, depth, self.intrinsics)
            cloud_cam = preprocess_cloud(cloud_cam, voxel_leaf_size=voxel_leaf, enable_cluster=False)
            if cloud_cam.shape[0] < 200:
                raise RuntimeError(f"预处理后点云过少: {cloud_cam.shape[0]}")
            template_cloud = load_and_preprocess_template(Path(template_path), voxel_leaf_size=voxel_leaf)
            T_icp = estimate_grasp_pose_icp(
                scene_cloud=cloud_cam, template_cloud=template_cloud, icp_voxel_size=DEFAULT_ICP_VOXEL_SIZE
            )
            template_aligned = template_cloud @ T_icp[:3, :3].T + T_icp[:3, 3]
            T_base_cam = T_base_flange @ self._t_flange_cam
            result = estimate_flashlight_grasp_pose(
                cloud_cam=cloud_cam, template_aligned_cam=template_aligned, T_base_cam=T_base_cam,
                save_dir=self.debug_dir,
            )
            return result["T_base_tcp"], "几何法"

        T_pred = estimate_grasp_pose_from_bbox(
            mask=mask,
            depth=depth,
            intrinsics=self.intrinsics,
            T_base_flange=T_base_flange,
            T_flange_cam=self._t_flange_cam,
            template_path=template_path,
            icp_voxel_size=self._grasp["icp_voxel_size"],
            voxel_leaf_size=self._grasp["voxel_leaf_size"],
            save_dir=self.debug_dir,
            enable_cluster=True,
        )
        return T_pred, "ICP"

    def run(self):
        self.wait_ready()
        # 每次运行独占一个时间戳目录，调试产物不互相覆盖
        self.debug_dir = cfg_mod.DEBUG_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_teach_{self.object_name}"
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        log(f"示教产物目录: {self.debug_dir}")
        # 动臂之前先把相机快照落盘（注意：检测用的是 Home 到位后的最新帧，不是这张）
        cv2.imwrite(str(self.debug_dir / "00_rgb_before_home.png"), self.rgb_image)
        np.save(str(self.debug_dir / "00_depth_before_home.npy"), self.depth_image)
        self.move_to_home()
        T_predict, source = self.estimate_predict_pose()
        log(f"预测位姿（{source}）:\n{T_predict}")

        log("切重力补偿（mode=3），准备手拖...")
        self.arm.gravity_compensation()
        try:
            self.teacher.run(self.object_name, T_predict, source)
        finally:
            # 节点很快退出，发两次并短暂停留确保 DDS 把位置保持指令送到控制器
            for _ in range(2):
                self.arm.hold()
                time.sleep(0.1)
        log("示教完成，已切回位置保持。")


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--object", required=True, help="物体名（手电筒/手榴弹/烟雾弹）")
    parser.add_argument("--method", choices=["icp", "geometric"], default="geometric")
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = DragTeachNode(parsed.object, parsed.method)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    try:
        node.run()
    except (RuntimeError, ValueError) as exc:
        log(f"示教失败: {exc}")
        try:
            node.arm.hold()
        except Exception:
            pass
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
