"""
点云预处理：降采样、离群点去除、聚类
"""
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Optional
from modules import get_logger

log = get_logger(__name__)


# 默认参数
DEFAULT_VOXEL_LEAF_SIZE = 0.003  # 3mm


def preprocess_cloud(
    cloud: np.ndarray,
    voxel_leaf_size: float = DEFAULT_VOXEL_LEAF_SIZE,
    save_path: Optional[Path] = None,
    enable_cluster: bool = True
) -> np.ndarray:
    """
    点云预处理：体素降采样 + SOR离群点去除 + 最大簇提取

    Args:
        cloud: (N, 3) 输入点云
        voxel_leaf_size: 体素降采样边长（米）
        save_path: 保存路径（可选）
        enable_cluster: 是否提取最大簇

    Returns:
        processed_cloud: (M, 3) 预处理后的点云
    """
    if cloud.shape[0] < 10:
        log.warning(f"输入点云过少: {cloud.shape[0]} 个点")
        return cloud

    # 转换为Open3D点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cloud)

    log.info(f"预处理前: {cloud.shape[0]} 个点")

    # Step 1: 体素降采样
    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_leaf_size)
    log.info(f"降采样后: {len(pcd_down.points)} 个点")

    # Step 2: 统计离群点去除 (SOR)
    pcd_sor, _ = pcd_down.remove_statistical_outlier(
        nb_neighbors=20,
        std_ratio=2.0
    )
    log.info(f"SOR后: {len(pcd_sor.points)} 个点")

    # Step 3: 最大簇提取（可选）
    if enable_cluster and len(pcd_sor.points) > 10:
        labels = np.array(pcd_sor.cluster_dbscan(
            eps=voxel_leaf_size * 3,
            min_points=5
        ))

        if len(labels) > 0 and labels.max() >= 0:
            # 找到最大簇
            max_label = labels.max()
            cluster_sizes = [(labels == i).sum() for i in range(max_label + 1)]
            largest_cluster_idx = np.argmax(cluster_sizes)

            # 提取最大簇
            largest_cluster_mask = labels == largest_cluster_idx
            pcd_final = pcd_sor.select_by_index(
                np.where(largest_cluster_mask)[0]
            )
            log.info(f"最大簇: {len(pcd_final.points)} 个点 "
                         f"(共{max_label + 1}个簇)")
        else:
            log.warning("聚类失败，使用SOR结果")
            pcd_final = pcd_sor
    else:
        pcd_final = pcd_sor

    # 转回numpy
    processed_cloud = np.asarray(pcd_final.points, dtype=np.float32)

    # 保存
    if save_path is not None and processed_cloud.shape[0] > 0:
        o3d.io.write_point_cloud(str(save_path), pcd_final)
        log.info(f"预处理后点云已保存: {save_path}")

    return processed_cloud
