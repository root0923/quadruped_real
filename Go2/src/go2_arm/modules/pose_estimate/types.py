"""
相机内参数据类
"""
from dataclasses import dataclass


@dataclass
class CameraIntrinsics:
    """相机内参"""
    fx: float  # 焦距x
    fy: float  # 焦距y
    cx: float  # 主点x
    cy: float  # 主点y

    @classmethod
    def from_camera_info(cls, msg):
        """从 ROS1/ROS2 CameraInfo 消息创建。"""
        k = msg.k if hasattr(msg, "k") else msg.K
        return cls(fx=k[0], fy=k[4], cx=k[2], cy=k[5])
