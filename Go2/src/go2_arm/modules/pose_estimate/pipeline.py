"""
完整流水线：BBOX → 点云 → ICP → 抓取位姿
"""
import numpy as np
from pathlib import Path
from typing import Optional
from modules import get_logger

log = get_logger(__name__)

from .cloud_from_mask import mask_to_pointcloud
from .preprocess import preprocess_cloud, DEFAULT_VOXEL_LEAF_SIZE
from .icp_pose import (
    load_and_preprocess_template,
    estimate_grasp_pose_icp,
    DEFAULT_ICP_VOXEL_SIZE
)
from .types import CameraIntrinsics


def estimate_grasp_pose_from_bbox(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    T_base_flange: np.ndarray,
    T_flange_cam: np.ndarray,
    template_path: Path,
    icp_voxel_size: float = DEFAULT_ICP_VOXEL_SIZE,
    voxel_leaf_size: float = DEFAULT_VOXEL_LEAF_SIZE,
    save_dir: Optional[Path] = None,
    enable_cluster: bool = True,
) -> np.ndarray:
    """
    完整流水线：从BBOX的mask估计抓取位姿

    流程：
    1. 生成场景点云（camera系，光学坐标）
    2. 预处理
    3. 加载模板（camera系，光学坐标）
    4. ICP配准（在camera系下）→ T_cam_grasp
    5. 转换到base系：T_base_grasp = T_base_flange @ T_flange_cam @ T_cam_grasp

    Args:
        mask: (H, W) uint8数组，BBOX区域为255
        depth: (H, W) float32深度图，单位：米
        intrinsics: 相机内参
        T_base_flange: (4, 4) 拍照时刻法兰在base系下的位姿（从/end_effector/pose获取）
        T_flange_cam: (4, 4) 手眼标定，相机到法兰的固定变换（eye-in-hand）
        template_path: 模板PLY路径
        icp_voxel_size: ICP体素大小（米）
        voxel_leaf_size: 预处理体素降采样边长（米）
        save_dir: 中间文件保存目录（可选）
        enable_cluster: 是否提取最大簇

    Returns:
        T_base_grasp: (4, 4) base系下抓取位姿
    """
    log.info("="*60)
    log.info("抓取位姿估计流水线")
    log.info("="*60)

    # Step 1: 从mask和depth生成点云（相机系）
    log.info("\n[Step 1/4] 点云生成（相机系）")
    cloud_ply = save_dir / "01_cloud_initial.ply" if save_dir else None

    cloud_cam = mask_to_pointcloud(
        mask, depth, intrinsics, save_path=cloud_ply
    )

    if cloud_cam.shape[0] < 10:
        raise RuntimeError(
            f"原始点云过少: {cloud_cam.shape[0]} 个点，检查mask/depth对齐"
        )

    # Step 2: 预处理（降采样+SOR+聚类）
    log.info("\n[Step 2/4] 点云预处理")
    pp_ply = save_dir / "02_cloud_processed_cam.ply" if save_dir else None

    cloud_cam_processed = preprocess_cloud(
        cloud_cam,
        voxel_leaf_size=voxel_leaf_size,
        save_path=pp_ply,
        enable_cluster=enable_cluster,
    )

    if cloud_cam_processed.shape[0] < 10:
        raise RuntimeError(
            f"预处理后点云过少: {cloud_cam_processed.shape[0]} 个点"
        )

    # Step 3: 加载并预处理模板（camera系，与场景点云使用相同预处理）
    log.info("\n[Step 3/5] 加载并预处理模板")
    template_cloud = load_and_preprocess_template(
        template_path,
        voxel_leaf_size=voxel_leaf_size
    )

    # Step 4: ICP配准（在camera系下进行）
    log.info("\n[Step 4/5] ICP配准（camera系）")
    T_cam_grasp = estimate_grasp_pose_icp(
        scene_cloud=cloud_cam_processed,
        template_cloud=template_cloud,
        icp_voxel_size=icp_voxel_size,
        save_dir=save_dir,
    )

    log.info(f"ICP输出 T_cam_grasp (camera系):")
    log.info(f"  位置: {T_cam_grasp[:3, 3]}")

    # Step 5: 转换到base系
    # T_base_grasp = T_base_flange @ T_flange_cam @ T_cam_grasp
    log.info("\n[Step 5/5] 转换到base系")
    T_base_cam = T_base_flange @ T_flange_cam
    T_base_grasp = T_base_cam @ T_cam_grasp

    log.info(f"T_base_grasp (base系):")
    log.info(f"  位置: {T_base_grasp[:3, 3]}")

    log.info("="*60)
    log.info("抓取位姿估计完成")
    log.info("="*60)

    return T_base_grasp
