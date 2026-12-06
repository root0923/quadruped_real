"""
ICP位姿估计：场景点云与模板配准
模板和场景统一使用预处理
"""
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Optional
from modules import get_logger

log = get_logger(__name__)

from .preprocess import preprocess_cloud


# 默认参数
DEFAULT_ICP_VOXEL_SIZE = 0.005  # 5mm


def load_and_preprocess_template(
    template_path: Path,
    voxel_leaf_size: float
) -> np.ndarray:
    """
    加载并预处理模板点云（与场景点云使用相同预处理）

    Args:
        template_path: PLY文件路径
        voxel_leaf_size: 体素降采样边长（与场景点云一致）

    Returns:
        template_cloud: (N, 3) 预处理后的模板点云
    """
    if not template_path.exists():
        raise FileNotFoundError(f"模板文件不存在: {template_path}")

    pcd = o3d.io.read_point_cloud(str(template_path))
    template_cloud_raw = np.asarray(pcd.points, dtype=np.float32)

    log.info(f"加载模板: {template_path.name}, {template_cloud_raw.shape[0]} 个点")

    # 应用与场景点云相同的预处理
    template_cloud = preprocess_cloud(
        template_cloud_raw,
        voxel_leaf_size=voxel_leaf_size,
        save_path=None,
        enable_cluster=False  # 模板通常是单一物体，不需要聚类
    )

    log.info(f"模板预处理后: {template_cloud.shape[0]} 个点")

    return template_cloud


def estimate_grasp_pose_icp(
    scene_cloud: np.ndarray,
    template_cloud: np.ndarray,
    icp_voxel_size: float = DEFAULT_ICP_VOXEL_SIZE,
    save_dir: Optional[Path] = None
) -> np.ndarray:
    """
    ICP配准：scene_cloud ↔ template_cloud

    注意：scene_cloud和template_cloud都必须已经过预处理（降采样+SOR）
    且都在base系下

    Args:
        scene_cloud: (N, 3) 场景点云（已预处理，base系）
        template_cloud: (M, 3) 模板点云（已预处理，base系）
        icp_voxel_size: ICP配准时的距离阈值（米）
        save_dir: 保存目录（可选）

    Returns:
        T_base_grasp: (4, 4) 抓取位姿变换矩阵（base系）
    """
    if scene_cloud.shape[0] < 10:
        raise RuntimeError(f"场景点云过少: {scene_cloud.shape[0]} 个点")

    if template_cloud.shape[0] < 10:
        raise RuntimeError(f"模板点云过少: {template_cloud.shape[0]} 个点")

    log.info(f"ICP配准: scene={scene_cloud.shape[0]}, "
                 f"template={template_cloud.shape[0]}")

    # 转换为Open3D点云（已经预处理过，不再降采样）
    source_pcd = o3d.geometry.PointCloud()
    source_pcd.points = o3d.utility.Vector3dVector(scene_cloud)

    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(template_cloud)

    # 计算法线（用于FPFH特征提取）
    radius_normal = icp_voxel_size * 2
    source_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal, max_nn=30
        )
    )
    target_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal, max_nn=30
        )
    )

    # 检查法向量是否估计成功
    source_has_normals = source_pcd.has_normals() and len(source_pcd.normals) > 0
    target_has_normals = target_pcd.has_normals() and len(target_pcd.normals) > 0
    log.info(f"法向量估计: source={source_has_normals}, target={target_has_normals}")

    # 计算FPFH特征
    fpfh_radius = icp_voxel_size * 5
    log.info("计算FPFH特征...")
    source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        source_pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=fpfh_radius, max_nn=100)
    )
    target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        target_pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=fpfh_radius, max_nn=100)
    )

    # RANSAC全局配准（template → scene）— fitness不足则重启重试
    # RANSAC可能落进"fitness不错但朝向歪"的错误盆地，ICP精修无法跳出。
    # 首次fitness >= 阈值即直接进入ICP；否则交替 mutual_filter 开/关重试（最多4次）。
    log.info("RANSAC全局配准（template → scene）...")
    distance_threshold = icp_voxel_size * 2.0  # 放宽阈值从1.5到2.0

    RANSAC_FITNESS_THRESHOLD = 0.98
    RANSAC_MAX_ATTEMPTS = 4

    best_result = None
    for attempt in range(RANSAC_MAX_ATTEMPTS):
        mutual_filter = (attempt % 2 == 0)
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            target_pcd, source_pcd,  # 注意：template → scene
            target_fpfh, source_fpfh,
            mutual_filter=mutual_filter,
            max_correspondence_distance=distance_threshold,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
            ],
            # confidence是概率(≤1.0)，传>1的值会使置信度早停失效导致跑满全部迭代；
            # 实测真实数据上(100000, 0.999)与(4000000, 500)最终ICP结果一致，但耗时8s→0.02s
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
        )
        log.info(f"RANSAC attempt {attempt + 1}/{RANSAC_MAX_ATTEMPTS} "
                     f"mutual_filter={mutual_filter}: "
                     f"fitness={result.fitness:.4f}, "
                     f"inlier_rmse={result.inlier_rmse * 1000:.1f}mm")

        if best_result is None or result.fitness > best_result.fitness:
            best_result = result

        if best_result.fitness >= RANSAC_FITNESS_THRESHOLD:
            break

    result_ransac = best_result
    log.info(f"RANSAC完成: fitness={result_ransac.fitness:.4f} "
                 f"(阈值{RANSAC_FITNESS_THRESHOLD})")
    if result_ransac.fitness < RANSAC_FITNESS_THRESHOLD:
        log.warning(f"RANSAC {RANSAC_MAX_ATTEMPTS}次后fitness仍低于"
                     f"{RANSAC_FITNESS_THRESHOLD}，使用最优结果继续，配准可能歪")

    # ICP精细配准（template → scene）- 直接使用Point-to-Point
    log.info("ICP精细配准（template → scene）- Point-to-Point...")

    # 增加距离阈值以提高鲁棒性
    icp_distance_threshold = distance_threshold * 1.5

    # Point-to-Point ICP
    result_icp = o3d.pipelines.registration.registration_icp(
        target_pcd, source_pcd,
        icp_distance_threshold,
        result_ransac.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
    )

    log.info(f"Point-to-Point ICP完成: fitness={result_icp.fitness:.4f}, "
                 f"rmse={result_icp.inlier_rmse:.6f}")

    # 如果fitness过低，使用RANSAC结果
    if result_icp.fitness < 0.3:
        log.warning(f"Point-to-Point ICP fitness过低({result_icp.fitness:.4f})，使用RANSAC结果")
        result_icp = result_ransac

    T_base_grasp = result_icp.transformation

    # 保存结果
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 保存变换矩阵
        np.save(save_dir / "03_icp_transform.npy", T_base_grasp)

        # 保存配准后的模板点云（绿色）- template变换后应与scene重合
        template_transformed = target_pcd.transform(T_base_grasp)
        template_transformed.paint_uniform_color([0, 1, 0])  # 绿色
        o3d.io.write_point_cloud(
            str(save_dir / "03_template_aligned.ply"),
            template_transformed
        )

        # 保存场景点云（红色）- 不变换
        scene_colored = o3d.geometry.PointCloud(source_pcd)
        scene_colored.paint_uniform_color([1, 0, 0])  # 红色
        o3d.io.write_point_cloud(
            str(save_dir / "03_scene.ply"),
            scene_colored
        )

        # 保存对比点云（模板绿色+场景红色）
        combined = template_transformed + scene_colored
        o3d.io.write_point_cloud(
            str(save_dir / "03_comparison.ply"),
            combined
        )

        log.info(f"ICP结果已保存: {save_dir}")
        log.info(f"  - 模板变换后（绿色）: 03_template_aligned.ply")
        log.info(f"  - 场景点云（红色）: 03_scene.ply")
        log.info(f"  - 对比点云: 03_comparison.ply")

    return T_base_grasp
