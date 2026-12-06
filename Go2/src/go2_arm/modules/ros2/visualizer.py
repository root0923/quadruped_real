"""RViz 可视化（rclpy）。坐标系名是方舟自报坐标系，RViz 的 Fixed Frame 设成它即可显示。"""
import struct

import numpy as np
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from modules import get_logger
from modules.ros2 import poses

log = get_logger(__name__)


class GraspVisualizer:
    """抓取流水线可视化器：GraspVisualizer(node)。"""

    def __init__(self, node):
        self._node = node
        self.bbox_pub = node.create_publisher(Marker, '/grasp_pipeline/bbox_marker', 1)
        self.cloud_pub = node.create_publisher(PointCloud2, '/grasp_pipeline/pointcloud', 1)
        self.grasp_pose_pub = node.create_publisher(MarkerArray, '/grasp_pipeline/grasp_pose', 1)
        self.approach_pose_pub = node.create_publisher(Marker, '/grasp_pipeline/approach_pose', 1)

    def _now(self):
        return self._node.get_clock().now().to_msg()

    def publish_pointcloud(self, cloud: np.ndarray, frame_id: str = poses.ARX_FRAME_ID,
                           color: tuple = (0.0, 0.0, 1.0)):
        """(N, 3) 点云发布到 RViz。"""
        cloud = np.asarray(cloud, dtype=np.float64)
        if cloud.shape[0] == 0:
            log.warning("点云为空，跳过发布")
            return

        r, g, b = [int(c * 255) for c in color]
        rgb_int = (r << 16) | (g << 8) | b
        blob = b''.join(struct.pack('fffI', float(x), float(y), float(z), rgb_int)
                        for x, y, z in cloud)

        pc2 = PointCloud2()
        pc2.header.stamp = self._now()
        pc2.header.frame_id = frame_id
        pc2.height = 1
        pc2.width = int(cloud.shape[0])
        pc2.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1),
        ]
        pc2.is_bigendian = False
        pc2.point_step = 16
        pc2.row_step = 16 * int(cloud.shape[0])
        pc2.is_dense = True
        pc2.data = bytes(blob)
        self.cloud_pub.publish(pc2)
        log.info(f"发布点云到RViz: {cloud.shape[0]} 个点")

    def publish_grasp_pose(self, T_grasp: np.ndarray, frame_id: str = poses.ARX_FRAME_ID,
                           label: str = "grasp_pose"):
        """4×4 位姿发布成三色坐标轴。"""
        T_grasp = np.asarray(T_grasp, dtype=np.float64)
        pos = T_grasp[:3, 3]
        R = T_grasp[:3, :3]
        marker_array = MarkerArray()
        marker_array.markers = [
            self._axis_marker(0, pos, R, [1, 0, 0], [1, 0, 0], frame_id, label),
            self._axis_marker(1, pos, R, [0, 1, 0], [0, 1, 0], frame_id, label),
            self._axis_marker(2, pos, R, [0, 0, 1], [0, 0, 1], frame_id, label),
        ]
        self.grasp_pose_pub.publish(marker_array)
        log.info(f"发布抓取位姿 '{label}' 到RViz")

    def publish_approach_pose(self, T_approach: np.ndarray, frame_id: str = poses.ARX_FRAME_ID):
        """接近位姿发布成半透明箭头。"""
        T_approach = np.asarray(T_approach, dtype=np.float64)
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self._now()
        marker.ns = "approach_pose"
        marker.id = 0
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.pose.position.x = float(T_approach[0, 3])
        marker.pose.position.y = float(T_approach[1, 3])
        marker.pose.position.z = float(T_approach[2, 3])
        qx, qy, qz, qw = poses.matrix_to_xyz_quat(T_approach)[3:]
        marker.pose.orientation.x, marker.pose.orientation.y = qx, qy
        marker.pose.orientation.z, marker.pose.orientation.w = qz, qw
        marker.scale.x = 0.10
        marker.scale.y = 0.02
        marker.scale.z = 0.02
        marker.color = ColorRGBA(r=0.0, g=0.5, b=1.0, a=0.5)
        marker.lifetime = Duration(sec=5)
        self.approach_pose_pub.publish(marker)
        log.info("发布接近位姿到RViz")

    def _axis_marker(self, marker_id, pos, R, axis, color, frame_id, ns):
        end = pos + R @ (np.asarray(axis, dtype=np.float64) * 0.08)
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self._now()
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.points = [Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
                         Point(x=float(end[0]), y=float(end[1]), z=float(end[2]))]
        marker.scale.x = 0.01
        marker.scale.y = 0.02
        marker.scale.z = 0.02
        marker.color = ColorRGBA(r=float(color[0]), g=float(color[1]), b=float(color[2]), a=1.0)
        marker.lifetime = Duration(sec=5)
        return marker
