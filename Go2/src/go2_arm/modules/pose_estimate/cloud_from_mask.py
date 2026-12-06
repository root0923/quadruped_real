"""
点云生成：从mask和深度图生成点云
"""
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Optional
from modules import get_logger

log = get_logger(__name__)

from .types import CameraIntrinsics


def mask_to_pointcloud(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    save_path: Optional[Path] = None
) -> np.ndarray:
    """
    从mask和深度图生成点云（相机坐标系）

    Args:
        mask: (H, W) uint8数组，前景区域为255
        depth: (H, W) float32深度图，单位：米
        intrinsics: 相机内参
        save_path: 保存PLY路径（可选）

    Returns:
        cloud: (N, 3) 点云，相机坐标系，单位：米
    """
    height, width = mask.shape
    points = []

    # 遍历mask前景像素
    foreground_coords = np.argwhere(mask > 0)  # (N, 2) [y, x]

    for y, x in foreground_coords:
        z = depth[y, x]

        # 过滤无效深度
        if not np.isfinite(z) or z <= 0.0 or z > 10.0:
            continue

        # 针孔相机模型反投影
        x_cam = (x - intrinsics.cx) * z / intrinsics.fx
        y_cam = (y - intrinsics.cy) * z / intrinsics.fy
        points.append([x_cam, y_cam, z])

    cloud = np.array(points, dtype=np.float32)

    log.info(f"mask_to_pointcloud: {cloud.shape[0]} 个点")

    # 保存
    if save_path is not None and cloud.shape[0] > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(cloud)
        o3d.io.write_point_cloud(str(save_path), pcd)
        log.info(f"点云已保存: {save_path}")

    return cloud
