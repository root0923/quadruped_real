"""相机话题与图像解码的统一入口（真机：腕部 Intel RealSense，realsense2_camera rs_launch.py 默认话题）。"""
import numpy as np

# 对齐到彩色图的深度：像素与彩色图一一对应，mask 可以直接套用
DEFAULT_RGB_TOPIC = "/camera/color/image_raw"
DEFAULT_DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"
DEFAULT_INFO_TOPIC = "/camera/color/camera_info"
DEFAULT_RAW_DEPTH_TOPIC = "/camera/depth/image_rect_raw"
DEFAULT_RAW_INFO_TOPIC = "/camera/depth/camera_info"
DEFAULT_ALIGNED_INFO_TOPIC = "/camera/aligned_depth_to_color/camera_info"
# 驱动内部对齐生成的点云（需 pointcloud.enable:=true），与彩色图像素天然一一对应
DEFAULT_CLOUD_TOPIC = "/camera/depth/color/points"

DEPTH_OPTICAL_FRAME = "camera_depth_optical_frame"
COLOR_OPTICAL_FRAME = "camera_color_optical_frame"


def sensor_qos(depth=1):
    """图像用 QoS：只留最新一帧，丢帧不重传。"""
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
    )


def depth_to_meters(bridge, msg):
    """sensor_msgs/Image → float32 深度图（米）。RealSense 发 16UC1 毫米，别的相机可能是 32FC1 米。"""
    if msg.encoding in ("16UC1", "mono16"):
        return bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough").astype(np.float32) * 0.001
    return bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")


class DepthSelfAligner:
    """原始深度 → 真 aligned 深度图（彩色几何，float32 米）。

    驱动 4.51.1 的 aligned_depth_to_color 是假对齐（逐像素等于原始深度），
    直接配彩色内参反投影会有基线错位（基线≈15mm，0.5m 处约 15px）。这里
    复刻 save_pointcloud.py 的自对齐几何：
        深度内参反投影 → TF 外参(depth→color 光学系) → 彩色内参投影散点
    同一彩色像素多次命中取最近深度（可见表面）；外参是静态 TF，只查一次。
    """

    def __init__(self, node, log=None, tf_timeout=5.0):
        from tf2_ros import Buffer, TransformListener
        self._node = node
        self._log = log or (lambda m: None)
        self._tf_timeout = tf_timeout
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node, spin_thread=True)
        self._T_dc = None

    def _extrinsic(self):
        if self._T_dc is None:
            from rclpy.duration import Duration
            from rclpy.time import Time
            tr = self._tf_buffer.lookup_transform(
                COLOR_OPTICAL_FRAME, DEPTH_OPTICAL_FRAME,
                Time(),
                timeout=Duration(seconds=self._tf_timeout))
            q, t = tr.transform.rotation, tr.transform.translation
            T = np.eye(4)
            T[:3, :3] = np.array([
                [1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.z * q.w), 2 * (q.x * q.z + q.y * q.w)],
                [2 * (q.x * q.y + q.z * q.w), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.x * q.w)],
                [2 * (q.x * q.z - q.y * q.w), 2 * (q.y * q.z + q.x * q.w), 1 - 2 * (q.x * q.x + q.y * q.y)],
            ])
            T[:3, 3] = [t.x, t.y, t.z]
            self._T_dc = T
            self._log(f"depth→color 外参已获取: t=[{t.x:.4f}, {t.y:.4f}, {t.z:.4f}] m")
        return self._T_dc

    def align(self, depth_m, depth_k, color_k, color_hw):
        """depth_m: (H_d,W_d) float32 米（原始深度几何）；depth_k/color_k: (fx,fy,cx,cy)；
        color_hw: 彩色图 (H_c,W_c)。返回 (H_c,W_c) float32 米，无效处为 0。"""
        T = self._extrinsic()
        vv_d, uu_d = np.nonzero(depth_m > 1e-3)
        if uu_d.size == 0:
            return np.zeros(color_hw, np.float32)
        z = depth_m[vv_d, uu_d]
        pts = np.stack([(uu_d - depth_k[2]) * z / depth_k[0],
                        (vv_d - depth_k[3]) * z / depth_k[1],
                        z], axis=1)
        pts_c = pts @ T[:3, :3].T + T[:3, 3]
        zc = pts_c[:, 2]
        uc = np.round(pts_c[:, 0] / zc * color_k[0] + color_k[2]).astype(np.int32)
        vc = np.round(pts_c[:, 1] / zc * color_k[1] + color_k[3]).astype(np.int32)
        h_c, w_c = color_hw
        ok = (zc > 1e-3) & (uc >= 0) & (uc < w_c) & (vc >= 0) & (vc < h_c)
        aligned = np.full((h_c, w_c), np.inf, np.float32)
        np.minimum.at(aligned, (vc[ok], uc[ok]), zc[ok])
        aligned[~np.isfinite(aligned)] = 0.0
        return aligned
