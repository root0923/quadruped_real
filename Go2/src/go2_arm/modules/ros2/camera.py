"""相机话题与图像解码的统一入口（真机：腕部 Intel RealSense，realsense2_camera rs_launch.py 默认话题）。"""
import numpy as np
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

# 对齐到彩色图的深度：像素与彩色图一一对应，mask 可以直接套用
DEFAULT_RGB_TOPIC = "/camera/color/image_raw"
DEFAULT_DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"
DEFAULT_INFO_TOPIC = "/camera/color/camera_info"


def sensor_qos(depth=1):
    """图像用 QoS：只留最新一帧，丢帧不重传。"""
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
