#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓取视觉主节点（ROS2）：接收抓取指令 → 回 Home 拍照 → BBOX 检测 → 点云位姿估计 → teach 修正 → 发布目标位姿。

流程：
  收到 /grasp_command → 调 /go2_arm/go_home 回拍照位 → 拍照快照 → 调 /fm9g_bbox_detect
  → 点云提取与位姿估计（几何法/ICP）→ 应用 teach 修正与 z_offset → 发布 /arm_end_pose_quaternion 给 go2_grasp
  → 等 /pick_place_result → 转发 /grasp_result。

全部位姿都在方舟控制器自报坐标系下，法兰位姿直接来自 /arm_status。
相机是腕部 RealSense（话题见 modules/ros2/camera.py，可用 ROS 参数 rgb_topic / depth_topic / camera_info_topic 改）。
"""
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

GO_ARM_DIR = Path(__file__).resolve().parent.parent
if str(GO_ARM_DIR) not in sys.path:
    sys.path.insert(0, str(GO_ARM_DIR))

import cv2
import numpy as np
import rclpy
from modules.ros2.cvbridge import CvBridge, CvBridgeError
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger

from go2_arm.srv import BBoxDetect
from modules import config as cfg_mod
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
from modules.ros2.arx_link import ArxLink
from modules.ros2.camera import (
    DEFAULT_INFO_TOPIC,
    DEFAULT_RAW_DEPTH_TOPIC,
    DEFAULT_RAW_INFO_TOPIC,
    DEFAULT_RGB_TOPIC,
    DepthSelfAligner,
    depth_to_meters,
    sensor_qos,
)
from modules.ros2.visualizer import GraspVisualizer
from modules.run_logger import get_logger
from modules.pose_estimate.symmetry import disambiguate_symmetric_grasp
from modules.pose_estimate.teach import apply_correction

HOME_SERVICE = "/go2_arm/go_home"
HOME_TIMEOUT_SEC = 45.0     # 回 Home 服务的最长等待（含从回位姿态折返）
HOME_SETTLE_SEC = 2.0       # 到 Home 后等臂稳定、深度/曝光收敛，再取检测帧


class Go2GraspNode(Node):
    """Go2 抓取主节点（视觉感知与位姿估计）。"""

    def __init__(self, cfg_data=None):
        super().__init__("go2_grasp_node")
        cb_group = ReentrantCallbackGroup()

        data = cfg_data if cfg_data is not None else cfg_mod.load()
        self._arm_cfg = cfg_mod.arm_settings(data)
        self._grasp = cfg_mod.grasp_settings(data)
        self._t_flange_cam = cfg_mod.flange_cam_transform(data)
        self._debug_save = self._grasp["debug_save_images"]
        if self._debug_save:
            cfg_mod.DEBUG_DIR.mkdir(parents=True, exist_ok=True)

        self.bridge = CvBridge()
        self.rgb_image = None
        self.depth_image = None
        self.camera_intrinsics = None

        self._active = False
        self.waiting_for_execution = False
        self.pick_place_result = None

        self.logger = get_logger()
        self.current_task_name = None
        self.run_start_time = None

        rgb_topic = self.declare_parameter("rgb_topic", DEFAULT_RGB_TOPIC).value
        depth_topic = self.declare_parameter("depth_topic", DEFAULT_RAW_DEPTH_TOPIC).value
        info_topic = self.declare_parameter("camera_info_topic", DEFAULT_INFO_TOPIC).value
        depth_info_topic = self.declare_parameter("depth_camera_info_topic", DEFAULT_RAW_INFO_TOPIC).value

        # 原始深度 → 自对齐成彩色几何（驱动 aligned 话题是假对齐，配彩色内参有基线错位）
        self._raw_depth_m = None
        self._depth_k = None
        self._color_hw = None
        self._aligner = DepthSelfAligner(self, log=lambda m: self.get_logger().info(m))

        # 读当前法兰位姿用（方舟坐标系）；这里只订阅反馈，不发指令
        self.arm = ArxLink(
            self,
            gripper_max_width=self._arm_cfg["gripper_max_width"],
            gripper_open_cmd=self._arm_cfg["gripper_open_cmd"],
            gripper_close_cmd=self._arm_cfg["gripper_close_cmd"],
            callback_group=cb_group,
        )

        self.bbox_detect_client = self.create_client(
            BBoxDetect, "/fm9g_bbox_detect", callback_group=cb_group
        )
        self.home_client = self.create_client(Trigger, HOME_SERVICE, callback_group=cb_group)

        self.visualizer = GraspVisualizer(self)

        self.camera_info_sub = self.create_subscription(
            CameraInfo, info_topic, self.camera_info_callback, 10, callback_group=cb_group
        )
        self.depth_info_sub = self.create_subscription(
            CameraInfo, depth_info_topic, self.depth_info_callback, 10, callback_group=cb_group
        )
        self.rgb_sub = self.create_subscription(
            Image, rgb_topic, self.rgb_callback, sensor_qos(), callback_group=cb_group
        )
        self.depth_sub = self.create_subscription(
            Image, depth_topic, self.depth_callback, sensor_qos(), callback_group=cb_group
        )
        self.grasp_cmd_sub = self.create_subscription(
            String, "/grasp_command", self.grasp_command_callback, 10, callback_group=cb_group
        )
        self.pick_place_result_sub = self.create_subscription(
            Bool, "/pick_place_result", self.pick_place_result_callback, 10, callback_group=cb_group
        )

        self.ee_target_pub = self.create_publisher(
            Float64MultiArray, "/arm_end_pose_quaternion", 10
        )
        self.grasp_result_pub = self.create_publisher(Bool, "/grasp_result", 1)

        self.get_logger().info(
            "Go2GraspNode 初始化完成: rgb=%s depth=%s info=%s；等待相机数据和抓取指令..."
            % (rgb_topic, depth_topic, info_topic)
        )

    def camera_info_callback(self, msg: CameraInfo):
        if self.camera_intrinsics is None:
            self.camera_intrinsics = CameraIntrinsics.from_camera_info(msg)
            self._color_hw = (msg.height, msg.width)
            self.get_logger().info(
                f"彩色内参: fx={self.camera_intrinsics.fx:.2f}, fy={self.camera_intrinsics.fy:.2f}, "
                f"cx={self.camera_intrinsics.cx:.2f}, cy={self.camera_intrinsics.cy:.2f}"
            )
            self.destroy_subscription(self.camera_info_sub)
            self.camera_info_sub = None
            self._maybe_align()

    def depth_info_callback(self, msg: CameraInfo):
        if self._depth_k is None:
            k = msg.k
            self._depth_k = (k[0], k[4], k[2], k[5])
            self._maybe_align()

    def _maybe_align(self):
        """原始深度 + 两套内参齐了就重投影成真 aligned 深度（彩色几何）。"""
        if self._raw_depth_m is None or self._depth_k is None or self._color_hw is None:
            return
        k = self.camera_intrinsics
        self.depth_image = self._aligner.align(
            self._raw_depth_m, self._depth_k, (k.fx, k.fy, k.cx, k.cy), self._color_hw
        )

    def rgb_callback(self, msg: Image):
        try:
            self.rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"RGB 转换失败: {e}")

    def depth_callback(self, msg: Image):
        try:
            self._raw_depth_m = depth_to_meters(self.bridge, msg)
            self._maybe_align()
        except CvBridgeError as e:
            self.get_logger().error(f"Depth 转换失败: {e}")

    def pick_place_result_callback(self, msg: Bool):
        if not self.waiting_for_execution:
            return
        self.get_logger().info(f"收到机械臂执行结果: {'成功' if msg.data else '失败'}")
        self.logger.log("grasp_node", f"机械臂执行结果: {'成功' if msg.data else '失败'}")
        self.pick_place_result = msg.data
        self.waiting_for_execution = False
        self._active = False
        self.grasp_result_pub.publish(msg)
        self._save_run_summary(success=msg.data)

    def _fail(self, error: str):
        self.get_logger().error(f"抓取流程失败: {error}")
        self.logger.log("grasp_node", f"抓取流程失败: {error}\n{traceback.format_exc()}")
        self.grasp_result_pub.publish(Bool(data=False))
        self.waiting_for_execution = False
        self._active = False
        self._save_run_summary(success=False, error=error)

    def go_home(self):
        """让 go2_grasp 先回拍照位：抓完可能停在回位姿态，从那里拍的照不能用。"""
        if not self.home_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"{HOME_SERVICE} 服务不可用（go2_grasp 未运行？）")
        future = self.home_client.call_async(Trigger.Request())
        deadline = time.monotonic() + HOME_TIMEOUT_SEC
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not future.done():
            raise RuntimeError(f"回 Home 超过 {HOME_TIMEOUT_SEC:.0f}s 未完成")
        response = future.result()
        if not response.success:
            raise RuntimeError(f"回 Home 失败: {response.message}")

    def grasp_command_callback(self, msg: String):
        command = msg.data
        self.get_logger().info(f"收到抓取指令: {command}")
        if self._active:
            self.get_logger().warn("上一个抓取任务还没结束，忽略新指令")
            return

        if self.rgb_image is None or self.depth_image is None:
            self.get_logger().warn("相机数据未就绪，忽略指令")
            self.grasp_result_pub.publish(Bool(data=False))
            return
        if self.camera_intrinsics is None:
            self.get_logger().warn("相机内参未获取，忽略指令")
            self.grasp_result_pub.publish(Bool(data=False))
            return

        self._active = True
        _, obj_name = cfg_mod.get_query_for_object(command)
        self.current_task_name = obj_name
        self.run_start_time = datetime.now()

        run_dir = self.logger.start_new_run(f"grasp_{obj_name}")
        self.logger.log("grasp_node", f"开始新的抓取任务: {command}（运行目录: {run_dir}）")

        try:
            self.go_home()
            time.sleep(HOME_SETTLE_SEC)
            snapshot_rgb = self.rgb_image.copy()
            snapshot_depth = self.depth_image.copy()
            self.execute_grasp_pipeline(command, snapshot_rgb, snapshot_depth)
            self.waiting_for_execution = True
            self.get_logger().info("等待机械臂执行完成（订阅 /pick_place_result）...")
            self.logger.log("grasp_node", "视觉处理完成，等待机械臂执行...")
        except Exception as e:
            self._fail(str(e))

    def execute_grasp_pipeline(self, command: str, rgb_image: np.ndarray, depth_image: np.ndarray):
        query, obj_name = cfg_mod.get_query_for_object(command)
        use_geometric = obj_name in self._grasp["geometric_objects"]
        self.get_logger().info(
            f"目标物体: {obj_name}，方案: {'几何法' if use_geometric else 'ICP'}，query: {query}"
        )
        self.logger.log("grasp_node", f"目标物体: {obj_name}，方案: {'几何法' if use_geometric else 'ICP'}")

        template_path = self._grasp["templates"].get(obj_name)
        if template_path is None or not template_path.exists():
            raise RuntimeError(f"模板文件不存在: {template_path}")

        correction_map = (
            self._grasp["geometric_corrections"] if use_geometric else self._grasp["icp_corrections"]
        )
        correction_path = correction_map.get(obj_name)
        if correction_path is None or not correction_path.exists():
            hint = f"drag_teach_node.py --object {obj_name}" + (" --method geometric" if use_geometric else "")
            raise RuntimeError(f"Correction 文件不存在: {correction_path}（请先运行 {hint}）")

        bbox_xyxy = self._detect_bbox(rgb_image, query)
        h, w = rgb_image.shape[:2]
        expand = 20
        bbox_xyxy = [
            max(int(bbox_xyxy[0]) - expand, 0),
            max(int(bbox_xyxy[1]) - expand, 0),
            min(int(bbox_xyxy[2]) + expand, w - 1),
            min(int(bbox_xyxy[3]) + expand, h - 1),
        ]
        self.get_logger().info(f"BBOX（扩张 {expand}px 后）: {bbox_xyxy}")

        if self._debug_save:
            self._save_debug_bbox_image(bbox_xyxy, obj_name, rgb_image)
            depth_norm = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
            cv2.imwrite(str(self.logger.get_image_path("depth_raw.jpg")), depth_norm.astype(np.uint8))

        mask = create_mask_from_bbox(bbox_xyxy, rgb_image.shape[:2])
        T_base_flange = self.arm.pose(timeout=2.0)
        save_dir = self.logger.current_run_dir if self._debug_save else None

        if use_geometric:
            T_base_grasp = self._estimate_geometric(
                mask=mask,
                depth_image=depth_image,
                T_base_flange=T_base_flange,
                template_path=template_path,
                save_dir=save_dir,
            )
        else:
            T_base_grasp = estimate_grasp_pose_from_bbox(
                mask=mask,
                depth=depth_image,
                intrinsics=self.camera_intrinsics,
                T_base_flange=T_base_flange,
                T_flange_cam=self._t_flange_cam,
                template_path=template_path,
                icp_voxel_size=self._grasp["icp_voxel_size"],
                voxel_leaf_size=self._grasp["voxel_leaf_size"],
                save_dir=save_dir,
                enable_cluster=True,
            )

            reference_path = correction_path.parent / f"{correction_path.stem}_reference.npy"
            if reference_path.exists():
                try:
                    T_base_grasp = disambiguate_symmetric_grasp(
                        T_base_grasp=T_base_grasp,
                        template_path=template_path,
                        T_reference=np.load(reference_path),
                        symmetry_tol=self._grasp["symmetry_tol"],
                    )
                except Exception as e:
                    self.get_logger().warn(f"对称性消歧失败，沿用原始 ICP 结果: {e}")

        T_target = apply_correction(T_base_grasp, correction_path)
        z_off = self._grasp["z_offset"].get(obj_name, 0.0)
        if z_off != 0.0:
            T_target[2, 3] += z_off
            self.get_logger().info(f"应用 z 偏移: {z_off * 100:+.1f} cm")

        self.logger.log("grasp_node", f"最终目标位姿:\n{T_target}")
        self._publish_target_pose(T_target)
        self._visualize_all(T_base_grasp, T_target)

    def _detect_bbox(self, rgb_image: np.ndarray, query: str) -> list:
        if not self.bbox_detect_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("BBOX 检测服务 /fm9g_bbox_detect 不可用（go2_brain 未运行？）")
        request = BBoxDetect.Request()
        request.image = self.bridge.cv2_to_imgmsg(rgb_image, encoding="bgr8")
        request.query = query
        future = self.bbox_detect_client.call_async(request)
        deadline = time.monotonic() + 60.0
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not future.done():
            raise RuntimeError("BBOX 检测服务超时（60s）")
        response = future.result()
        if not response.success:
            raise RuntimeError(f"BBOX 检测失败: {response.error_message}")
        return list(response.bbox_xyxy)

    def _estimate_geometric(self, mask, depth_image, T_base_flange, template_path, save_dir) -> np.ndarray:
        save_dir = Path(save_dir) if save_dir is not None else None
        voxel_leaf = self._grasp["voxel_leaf_size"]

        cloud_cam = mask_to_pointcloud(
            mask,
            depth_image,
            self.camera_intrinsics,
            save_path=save_dir / "01_cloud_initial.ply" if save_dir else None,
        )
        cloud_cam = preprocess_cloud(
            cloud_cam,
            voxel_leaf_size=voxel_leaf,
            save_path=save_dir / "02_cloud_processed.ply" if save_dir else None,
            enable_cluster=False,
        )
        if cloud_cam.shape[0] < 200:
            raise RuntimeError(f"预处理后点云过少: {cloud_cam.shape[0]}")

        T_base_cam = T_base_flange @ self._t_flange_cam
        template_cloud = load_and_preprocess_template(template_path, voxel_leaf_size=voxel_leaf_size)
        T_icp = estimate_grasp_pose_icp(
            scene_cloud=cloud_cam,
            template_cloud=template_cloud,
            icp_voxel_size=DEFAULT_ICP_VOXEL_SIZE,
            save_dir=save_dir,
        )
        template_aligned = template_cloud @ T_icp[:3, :3].T + T_icp[:3, 3]
        result = estimate_flashlight_grasp_pose(
            cloud_cam=cloud_cam,
            template_aligned_cam=template_aligned,
            T_base_cam=T_base_cam,
            save_dir=save_dir,
        )
        return result["T_base_tcp"]

    def _publish_target_pose(self, T_target: np.ndarray):
        xyzq = poses.matrix_to_xyz_quat(T_target)
        msg = Float64MultiArray()
        msg.data = xyzq
        self.ee_target_pub.publish(msg)
        self.get_logger().info(
            f"发布目标位姿: pos=[{xyzq[0]:.3f}, {xyzq[1]:.3f}, {xyzq[2]:.3f}], "
            f"quat=[{xyzq[3]:.3f}, {xyzq[4]:.3f}, {xyzq[5]:.3f}, {xyzq[6]:.3f}]"
        )

    def _visualize_all(self, T_base_grasp, T_target):
        self.visualizer.publish_grasp_pose(T_base_grasp, label="predicted_grasp")
        self.visualizer.publish_grasp_pose(T_target, label="target_pose")
        T_approach = T_target.copy()
        T_approach[2, 3] += 0.10
        self.visualizer.publish_approach_pose(T_approach)

    def _save_debug_bbox_image(self, bbox_xyxy, obj_name, rgb_image):
        img_debug = rgb_image.copy()
        x1, y1, x2, y2 = bbox_xyxy
        cv2.rectangle(img_debug, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            img_debug, f"{obj_name} [{x1},{y1},{x2},{y2}]", (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )
        cv2.imwrite(str(self.logger.get_image_path("bbox_detection.jpg")), img_debug)
        cv2.imwrite(str(self.logger.get_image_path("rgb_raw.jpg")), rgb_image)

    def _save_run_summary(self, success, error=None):
        if self.run_start_time is None:
            return
        summary = {
            "task_name": self.current_task_name,
            "success": success,
            "start_time": self.run_start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": (datetime.now() - self.run_start_time).total_seconds(),
        }
        if error:
            summary["error"] = error
        self.logger.save_summary(summary)


def main(args=None):
    rclpy.init(args=args)
    node = Go2GraspNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
