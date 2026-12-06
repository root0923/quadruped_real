"""
从BBOX提取点云
"""
import numpy as np
from modules import get_logger

log = get_logger(__name__)
from typing import Tuple


def create_mask_from_bbox(bbox_xyxy: list, image_shape: Tuple[int, int]) -> np.ndarray:
    """
    从BBOX创建mask

    Args:
        bbox_xyxy: [x1, y1, x2, y2] 像素坐标
        image_shape: (height, width)

    Returns:
        mask: (H, W) uint8数组，BBOX区域为255
    """
    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)

    x1, y1, x2, y2 = bbox_xyxy

    # 确保坐标在图像范围内
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    # 填充BBOX区域
    mask[y1:y2+1, x1:x2+1] = 255

    log.info(f"BBOX mask创建: [{x1},{y1},{x2},{y2}], "
                 f"前景像素={int(np.count_nonzero(mask))}")

    return mask


def extract_pointcloud_from_bbox_and_depth(
    bbox_xyxy: list,
    depth_image: np.ndarray,
    camera_intrinsics: dict,
    margin_px: int = 0
) -> np.ndarray:
    """
    从BBOX和深度图直接提取点云（备用方法，如果不用mask_to_pointcloud）

    Args:
        bbox_xyxy: [x1, y1, x2, y2] 像素坐标
        depth_image: (H, W) float32深度图，单位：米
        camera_intrinsics: {'fx', 'fy', 'cx', 'cy'}
        margin_px: BBOX边界收缩量（负数=向内收缩，正数=向外扩张）

    Returns:
        cloud: (N, 3) 点云，相机坐标系，单位：米
    """
    x1, y1, x2, y2 = bbox_xyxy
    fx = camera_intrinsics['fx']
    fy = camera_intrinsics['fy']
    cx = camera_intrinsics['cx']
    cy = camera_intrinsics['cy']

    # 应用margin（向内收缩避免边缘噪声）
    x1 = x1 - margin_px
    y1 = y1 - margin_px
    x2 = x2 + margin_px
    y2 = y2 + margin_px

    # 裁剪到图像范围
    height, width = depth_image.shape
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    points = []

    for v in range(y1, y2 + 1):
        for u in range(x1, x2 + 1):
            z = depth_image[v, u]

            # 过滤无效深度
            if not np.isfinite(z) or z <= 0.0 or z > 10.0:
                continue

            # 针孔相机模型反投影
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            points.append([x, y, z])

    cloud = np.array(points, dtype=np.float32)
    log.info(f"从BBOX提取点云: {cloud.shape[0]} 个点")

    return cloud
