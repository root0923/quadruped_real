#!/usr/bin/env python3
"""抓取调试节点（ROS2）：估计位姿 → 移动到目标上方和抓取点 → 回车闭合夹爪 → 回车返回 Home。

用于验证标定、示教修正、到位精度和夹持效果，不经过 go2_grasp，自己向机械臂发指令。
指令经官方插值节点（robot_cmd_interpolation_node）限速后到 X5Controller，所以要先起 X5Controller 和插值节点
（一键：scripts/start_debug_chain.sh）。不要同时开官方 visual_grasp、go2_grasp、real_arm.launch.py。
需要不限速的直发时加 --ros-args -p arm_backend:=direct（这时插值节点必须停掉）。

用法：
    ros2 run go2_arm grasp_debug_node.py --object 烟雾弹
    ros2 run go2_arm grasp_debug_node.py --object 手电筒 --no-correction
"""
import argparse
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

GO_ARM_DIR = Path(__file__).resolve().parent.parent
if str(GO_ARM_DIR) not in sys.path:
    sys.path.insert(0, str(GO_ARM_DIR))

import numpy as np
import rclpy
from modules.ros2.cvbridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from go2_arm.srv import BBoxDetect
from modules import config as cfg_mod
from modules.geometric.axis_grasp import estimate_flashlight_grasp_pose
from modules.pointcloud_extractor import create_mask_from_bbox
from modules.pose_estimate import (
    DEFAULT_ICP_VOXEL_SIZE,
    CameraIntrinsics,
    apply_correction,
    estimate_grasp_pose_from_bbox,
    estimate_grasp_pose_icp,
    load_and_preprocess_template,
    mask_to_pointcloud,
    preprocess_cloud,
)
from modules.pose_estimate.symmetry import disambiguate_symmetric_grasp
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
from modules.ros2.visualizer import GraspVisualizer


def log(message):
    print("[grasp_debug] " + str(message), flush=True)


class GraspDebugNode(Node):
    def __init__(self, object_name, method="auto", use_correction=True, approach_height=0.10,
                 cfg_data=None, input_fn=input):
        super().__init__("grasp_debug_node")
        self.object_name = object_name
        self.use_correction = use_correction
        self.approach_height = float(approach_height)
        self._input = input_fn
        self.bridge = CvBridge()

        data = cfg_data if cfg_data is not None else cfg_mod.load()
        self._arm_cfg = cfg_mod.arm_settings(data)
        self._grasp = cfg_mod.grasp_settings(data)
        self._home_pose = cfg_mod.home_pose(data)
        self._t_flange_cam = cfg_mod.flange_cam_transform(data)

        if object_name not in self._grasp["object_queries"]:
            raise ValueError(
                "未知物体 %r，可选：%s" % (object_name, "、".join(sorted(self._grasp["object_queries"])))
            )
        if method == "auto":
            self.method = "geometric" if object_name in self._grasp["geometric_objects"] else "icp"
        else:
            self.method = method

        rgb_topic = self.declare_parameter("rgb_topic", DEFAULT_RGB_TOPIC).value
        depth_topic = self.declare_parameter("depth_topic", DEFAULT_RAW_DEPTH_TOPIC).value
        info_topic = self.declare_parameter("camera_info_topic", DEFAULT_INFO_TOPIC).value
        depth_info_topic = self.declare_parameter("depth_camera_info_topic", DEFAULT_RAW_INFO_TOPIC).value

        self.rgb_image = None
        self.depth_image = None
        self.intrinsics = None
        self._raw_depth_m = None   # 原始深度（depth 光学几何），不做假对齐订阅
        self._depth_k = None       # (fx,fy,cx,cy) 深度内参
        self._color_hw = None
        self._aligner = DepthSelfAligner(self)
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
        self.visualizer = GraspVisualizer(self)
        self.bbox_client = self.create_client(BBoxDetect, "/fm9g_bbox_detect")

    def _on_rgb(self, msg):
        self.rgb_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def _on_depth(self, msg):
        self._raw_depth_m = depth_to_meters(self.bridge, msg)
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

    def _on_info(self, msg):
        if self.intrinsics is None:
            self.intrinsics = CameraIntrinsics.from_camera_info(msg)
            self._color_hw = (msg.height, msg.width)

    def _wait(self, predicate, what, timeout=30.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise RuntimeError(f"等待 {what} 超时")
            time.sleep(0.05)

    def _move_and_wait(self, T_target, tag, tol=0.02, timeout=15.0):
        xyzrpy = poses.matrix_to_xyzrpy(T_target)
        log(f"{tag} → pos=[{xyzrpy[0]:.3f}, {xyzrpy[1]:.3f}, {xyzrpy[2]:.3f}], "
            f"rpy=[{xyzrpy[3]:.2f}, {xyzrpy[4]:.2f}, {xyzrpy[5]:.2f}]")
        self.arm.move_to(T_target)
        if not self.arm.wait_until(T_target, tol=tol, timeout=timeout, resend=True):
            raise RuntimeError(f"{tag} 到位超时（{timeout:.0f}s）")

    def _detect_bbox(self, rgb_image, query):
        if not self.bbox_client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("/fm9g_bbox_detect 服务不可用（go2_brain 未运行？）")
        req = BBoxDetect.Request()
        req.image = self.bridge.cv2_to_imgmsg(rgb_image, encoding="bgr8")
        req.query = query
        future = self.bbox_client.call_async(req)
        self._wait(lambda: future.done(), "BBOX 检测结果", timeout=60.0)
        res = future.result()
        if not res.success:
            raise RuntimeError(f"BBOX 检测失败: {res.error_message}")
        return list(res.bbox_xyxy)

    def estimate_target(self):
        query, _ = cfg_mod.get_query_for_object(f"抓取{self.object_name}")
        rgb = self.rgb_image.copy()
        depth = self.depth_image.copy()
        T_base_flange = self.arm.pose(timeout=2.0)

        bbox = self._detect_bbox(rgb, query)
        vis = rgb.copy()
        cv2.rectangle(vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        cv2.imwrite(str(self.debug_dir / "00_rgb_bbox.png"), vis)
        h, w = rgb.shape[:2]
        bbox = [
            max(int(bbox[0]) - 20, 0),
            max(int(bbox[1]) - 20, 0),
            min(int(bbox[2]) + 20, w - 1),
            min(int(bbox[3]) + 20, h - 1),
        ]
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
            T_pred = estimate_flashlight_grasp_pose(
                cloud_cam=cloud_cam, template_aligned_cam=template_aligned, T_base_cam=T_base_cam,
                save_dir=self.debug_dir,
            )["T_base_tcp"]
            correction_path = self._grasp["geometric_corrections"].get(self.object_name)
        else:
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
            correction_path = self._grasp["icp_corrections"].get(self.object_name)
            if self.use_correction and correction_path is not None:
                ref = correction_path.parent / f"{correction_path.stem}_reference.npy"
                if ref.exists():
                    T_pred = disambiguate_symmetric_grasp(
                        T_base_grasp=T_pred,
                        template_path=template_path,
                        T_reference=np.load(ref),
                        symmetry_tol=self._grasp["symmetry_tol"],
                    )

        if self.use_correction:
            if correction_path is None or not correction_path.exists():
                raise RuntimeError(f"Correction 文件不存在: {correction_path}")
            T_target = apply_correction(T_pred, correction_path)
            z_off = self._grasp["z_offset"].get(self.object_name, 0.0)
            if z_off != 0.0:
                T_target[2, 3] += z_off
        else:
            T_target = T_pred.copy()

        return T_pred, T_target

    def run(self):
        log("等待相机数据与 /arm_status ...")
        self._wait(
            lambda: self.rgb_image is not None and self.depth_image is not None and self.intrinsics is not None,
            "相机数据",
        )
        self.arm.status(timeout=10.0)

        # 每次运行独占一个时间戳目录，调试产物不互相覆盖
        self.debug_dir = cfg_mod.DEBUG_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_debug_{self.object_name}"
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        log(f"调试产物目录: {self.debug_dir}")
        # 动臂之前先把相机快照落盘（注意：检测用的是 Home 到位后的最新帧，不是这张）
        cv2.imwrite(str(self.debug_dir / "00_rgb_before_home.png"), self.rgb_image)
        cv2.imwrite(str(self.debug_dir / "00_depth_before_home.png"),
                    np.clip(self.depth_image / 2.0 * 255, 0, 255).astype(np.uint8))
        np.save(str(self.debug_dir / "00_depth_before_home.npy"), self.depth_image)

        T_home = poses.xyzrpy_to_matrix(self._home_pose)
        # 到抓取位姿之前夹爪保持张开
        self.arm.set_gripper_width(self._grasp["gripper_open_width"])
        # 示教后臂停在手拖位姿，回 Home 是大跨度跳变，15s 不够
        self._move_and_wait(T_home, "回 Home", tol=0.03, timeout=30.0)
        # 等臂彻底稳定、深度/曝光收敛后再取检测帧
        time.sleep(2.0)

        T_pred, T_target = self.estimate_target()
        T_approach = T_target.copy()
        T_approach[2, 3] += self.approach_height

        self.visualizer.publish_grasp_pose(T_pred, label="predicted_grasp")
        self.visualizer.publish_grasp_pose(T_target, label="target_pose")
        self.visualizer.publish_approach_pose(T_approach)

        self._move_and_wait(T_approach, "Approach（目标上方）", tol=0.02)
        self._input("已到目标上方。按回车下降到抓取点: ")
        self._move_and_wait(T_target, "Descent（到达抓取位姿）", tol=0.02)

        self._input("已到抓取位姿。按回车闭合夹爪: ")
        # 目标位姿不变，只是把新的夹爪值随指令带出去
        self.arm.set_gripper_width(self._grasp["gripper_close_width"])
        self.arm.move_to(T_target)
        log(f"夹爪已闭合（开口 {self._grasp['gripper_close_width'] * 100:.1f} cm）")

        self._input("检查夹持情况，按回车抬升并返回 Home（夹爪保持闭合）: ")
        self._move_and_wait(T_approach, "抬升回 Approach", tol=0.03)
        self._move_and_wait(T_home, "返回 Home", tol=0.03, timeout=30.0)
        log("调试流程完成，已返回 Home，夹爪保持闭合。")


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--object", required=True, help="物体名（手电筒/手榴弹/烟雾弹）")
    parser.add_argument("--method", choices=["auto", "icp", "geometric"], default="auto")
    parser.add_argument("--no-correction", action="store_true", help="不叠加 teach 修正，直接走到预测位姿")
    parser.add_argument("--approach-height", type=float, default=0.10, help="接近点高度偏移（米）")
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = GraspDebugNode(
        parsed.object,
        method=parsed.method,
        use_correction=not parsed.no_correction,
        approach_height=parsed.approach_height,
    )
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    try:
        node.run()
    except (RuntimeError, ValueError) as exc:
        log(f"调试失败: {exc}")
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
