"""
手电筒轴对称几何抓取位姿估计

针对连续轴对称物体（手电筒：长轴方向直径有变化，每个圆切面都是圆）。
ICP对这类物体的解不唯一（绕轴任意旋转都能对上侧面点云），因此不用模板配准，
直接从场景几何构造确定性位姿：

  1. 模板mask分割: 场景点离对齐模板近(<TEMPLATE_OBJ_DIST)的为手电筒,
     远(>TEMPLATE_TABLE_DIST)的为桌面（roll歧义不影响mask, 圆柱自身对称）
  2. 桌面点最小二乘平面拟合 → 桌面法向量n（法向指向相机一侧）
  3. 物体点剔除贴近桌面的接触带
  4. 长轴估计：
     - 方向: PCA（细长物体最大特征向量，方向足够准）
     - 位置: 逐轴向bin"半径散度最小化"——回转体在正确轴心下同一轴向
       位置的所有点半径相同，轴心偏移会使bin内半径发散（2参数优化）
  5. 关于拟合轴反射补全点云 → 补全质心必在轴上 → 抓取中心
  6. 沿轴半径轮廓 → 头尾判定（端部偏离主体半径更大的一端为头）→ +a指向头部
  7. 物体系: x=+a(指向头部), z=+n(上), y=n×x
  8. T_base_tcp = T_base_cam @ T_cam_obj @ T_obj_tcp

所有点云计算在camera（光学）坐标系下进行，最后经T_base_cam转到base系。
"""
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Optional, Tuple
from scipy.optimize import minimize
from modules import get_logger

log = get_logger(__name__)

from modules.config import geometric_settings, load

# 算法常量来自 config/go_arm.yaml 的 geometric 段，模块加载时读取一次
_GEO = geometric_settings(load())
TEMPLATE_OBJ_DIST = _GEO["template_obj_dist"]
TEMPLATE_TABLE_DIST = _GEO["template_table_dist"]
MIN_TABLE_POINTS = _GEO["min_table_points"]
CONTACT_REMOVE_DIST = _GEO["contact_remove_dist"]
MIN_OBJECT_POINTS = _GEO["min_object_points"]
PROFILE_BINS = _GEO["profile_bins"]
PROFILE_SMOOTH_WINDOW = _GEO["profile_smooth_window"]
MIN_PROFILE_SAMPLES = _GEO["min_profile_samples"]
BODY_BIN_FRAC = _GEO["body_bin_frac"]
HEAD_END_BINS = _GEO["head_end_bins"]
END_DEV_AMBIG_MM = _GEO["end_dev_ambig_mm"]
AXIS_NORMAL_DEGENERACY_COS = _GEO["axis_normal_degeneracy_cos"]
R_OBJ_TCP = _GEO["r_obj_tcp"]
TCP_OFFSET_OBJ = _GEO["tcp_offset_obj"]


# ==================== Step 1: 模板mask分割 + 桌面拟合 ====================

def segment_by_template(
    cloud: np.ndarray,
    template_aligned: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    用对齐后的模板点云把场景点分成手电筒/桌面两部分。

    模板配准对手电筒存在roll歧义（连续轴对称），但不影响本步骤：
    圆柱关于长轴对称，粗对齐后模板与实际筒身仍重合。

    Returns:
        (object_cloud, table_cloud, dists, info)
    """
    ktree = o3d.geometry.KDTreeFlann(
        o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(template_aligned)))
    d2 = np.array([
        ktree.search_knn_vector_3d(p, 1)[2][0] for p in cloud
    ])
    dists = np.sqrt(d2)

    obj_mask = dists < TEMPLATE_OBJ_DIST
    table_mask = dists > TEMPLATE_TABLE_DIST

    object_cloud = cloud[obj_mask]
    table_cloud = cloud[table_mask]

    info = {
        "object_point_count": int(obj_mask.sum()),
        "table_point_count": int(table_mask.sum()),
        "dist_median_mm": float(np.median(dists) * 1000),
    }
    log.info(f"[geometric] 模板mask: 物体{obj_mask.sum()}点 / "
                  f"桌面{table_mask.sum()}点 / 共{len(cloud)}点 "
                  f"(中位距离{info['dist_median_mm']:.1f}mm)")
    return object_cloud, table_cloud, dists, info


def fit_table_plane(
    table_cloud: np.ndarray,
) -> Tuple[np.ndarray, float, dict]:
    """
    桌面点最小二乘平面拟合（SVD）。

    法向量符号约定：指向相机一侧（camera系下相机位于原点）。

    Returns:
        (normal, d, info)  平面方程: p·n + d = 0
    """
    centroid = table_cloud.mean(axis=0)
    d = table_cloud - centroid
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    normal = vt[2] / np.linalg.norm(vt[2])
    # 相机在原点，法向量指向相机: n · (0 - centroid) > 0
    if normal @ (-centroid) < 0:
        normal = -normal
    dd = -float(normal @ centroid)
    resid_mean = float(np.abs(d @ normal).mean())

    info = {
        "plane_residual_mean_mm": resid_mean * 1000,
        "plane_point_count": int(len(table_cloud)),
    }
    log.info(f"[geometric] 桌面拟合: {len(table_cloud)}点, "
                  f"残差均值{resid_mean*1000:.2f}mm, "
                  f"法向(camera系)={normal.round(4)}")
    return normal, dd, info


# ==================== Step 2: 长轴估计 ====================

def _pca_axis(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """返回(最大特征值方向, 质心)"""
    center = pts.mean(axis=0)
    d = pts - center
    cov = (d.T @ d) / len(pts)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, np.argmax(evals)]
    return axis, center


def _perp_basis(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """与u正交的单位正交基(e1, e2)"""
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = a - (a @ u) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return e1, e2


def _radial_scatter(offset: np.ndarray, pts: np.ndarray, u: np.ndarray,
                    e1: np.ndarray, e2: np.ndarray, center0: np.ndarray,
                    bin_edges: np.ndarray) -> float:
    """
    轴心在垂直于u的平面内从center0偏移offset后，各轴向bin内半径的L1散度之和。

    回转体在正确轴心下bin内半径恒定；轴心偏差越大bin内半径越发散。
    用中位数+L1，对端盖点和少量离群点鲁棒。

    注: 偏移方向⊥u，故t=(pts-c)·u对所有候选c是常数平移，bin划分不随offset变。
    """
    c = center0 + offset[0] * e1 + offset[1] * e2
    d = pts - c
    t = d @ u
    r = np.linalg.norm(d - np.outer(t, u), axis=1)
    idx = np.clip(np.digitize(t, bin_edges) - 1, 0, len(bin_edges) - 2)
    total = 0.0
    for b in range(len(bin_edges) - 1):
        m = idx == b
        if m.sum() >= 4:
            med = np.median(r[m])
            total += np.abs(r[m] - med).sum()
    return total


def fit_axis(pts: np.ndarray, bins: int = PROFILE_BINS
             ) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    长轴拟合: PCA定方向，半径散度最小化定轴心位置。

    Returns:
        (axis, center_on_axis, info)
    """
    u, center0 = _pca_axis(pts)
    e1, e2 = _perp_basis(u)

    t0 = (pts - center0) @ u
    bin_edges = np.unique(np.linspace(t0.min(), t0.max(), bins + 1))
    if len(bin_edges) < 4:
        raise RuntimeError(f"轴向bin过少: {len(bin_edges)-1}")

    res = minimize(
        _radial_scatter, np.zeros(2),
        args=(pts, u, e1, e2, center0, bin_edges),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 500},
    )
    offset_mm = np.linalg.norm(res.x) * 1000
    if offset_mm > 100:
        log.warning(f"[geometric] 轴心修正量异常大: {offset_mm:.1f}mm，"
                      f"点云可能异常")
    log.info(f"[geometric] 轴心修正: {res.x[0]*1000:+.1f}/{res.x[1]*1000:+.1f}mm "
                  f"(总{offset_mm:.1f}mm, 散度{res.fun:.4f})")

    center = center0 + res.x[0] * e1 + res.x[1] * e2
    info = {"axis_offset_mm": float(offset_mm),
            "scatter_final": float(res.fun)}
    return u, center, info


def _reflect_about_axis(pts: np.ndarray, axis: np.ndarray,
                        center: np.ndarray) -> np.ndarray:
    """把点关于过center、方向axis的直线反射（回转体补全）"""
    d = pts - center
    proj = np.outer(d @ axis, axis)
    return center + 2.0 * proj - d


def complete_cloud(observed: np.ndarray, axis: np.ndarray,
                   center: np.ndarray) -> np.ndarray:
    """
    关于拟合轴反射补全。补全点云的质心严格落在轴上
    （点与其反射的中点=垂足，垂足均在轴上）。
    """
    refl = _reflect_about_axis(observed, axis, center)
    return np.vstack([observed, refl])


# ==================== Step 3: 半径轮廓 → 头尾判定 ====================

def radius_profile(completed: np.ndarray, axis: np.ndarray,
                   center: np.ndarray, bins: int = PROFILE_BINS
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """
    沿轴的半径轮廓（回转体每个轴向位置的半径）。

    Returns:
        (t_centers, radii): 各bin中心的轴向坐标和该bin内半径的中位数
    """
    t = (completed - center) @ axis
    radial = completed - center - np.outer(t, axis)
    r = np.linalg.norm(radial, axis=1)

    edges = np.linspace(t.min(), t.max(), bins + 1)
    t_centers, radii = [], []
    for i in range(bins):
        upper = edges[i + 1] if i < bins - 1 else edges[i + 1] + 1e-9
        m = (t >= edges[i]) & (t < upper)
        if m.sum() >= 3:
            t_centers.append(0.5 * (edges[i] + edges[i + 1]))
            radii.append(np.median(r[m]))

    t_centers = np.array(t_centers)
    radii = np.array(radii)

    if len(radii) >= PROFILE_SMOOTH_WINDOW:
        kernel = np.ones(PROFILE_SMOOTH_WINDOW) / PROFILE_SMOOTH_WINDOW
        radii = np.convolve(radii, kernel, mode="same")
    return t_centers, radii


def orient_axis_by_end_deviation(axis: np.ndarray, t_centers: np.ndarray,
                                 radii: np.ndarray) -> Tuple[np.ndarray, dict]:
    """
    端部累计偏离判据确定长轴符号：+a指向头部。

    头 = 两端各取HEAD_END_BINS个bin，|r - 主体半径| 累计更大的那端
    （不管偏粗还是偏细）：
      - 手电筒: 灯头端直径大于筒身 → 偏离大
      - 手榴弹: 握柄端半径小于球体，且持续多个bin → 累计偏离大
                （蛋形两端单bin偏离相近，靠累计区分握柄与球体自然收尾）
      - 烟雾弹: 头部截面小于箱体 → 偏离大（轴拟合锥度的均匀小偏离累计不过真头部）
    主体半径取轮廓中段bin的中位数，对两端形状不敏感。

    注: 旧的一阶矩判据(粗端=头)对烟雾弹失效——箱体非回转体，轴拟合误差
    造成的轴向锥度会主导一阶矩且符号不稳定。
    """
    if len(radii) < MIN_PROFILE_SAMPLES:
        log.warning(f"[geometric] 半径轮廓有效bin不足({len(radii)})，"
                      f"无法判头尾，保留PCA符号")
        return axis, {"sign_determined": False}

    t_lo = np.quantile(t_centers, BODY_BIN_FRAC[0])
    t_hi = np.quantile(t_centers, BODY_BIN_FRAC[1])
    body_mask = (t_centers >= t_lo) & (t_centers <= t_hi)
    if body_mask.sum() < 2:
        log.warning("[geometric] 主体段bin不足，无法判头尾，保留PCA符号")
        return axis, {"sign_determined": False}

    k = min(HEAD_END_BINS, len(radii) // 3)  # 端部bin数不超过总bin的1/3
    body_r = float(np.median(radii[body_mask]))
    head_dev = float(np.abs(radii[-k:] - body_r).sum())  # +t端累计偏离
    tail_dev = float(np.abs(radii[:k] - body_r).sum())   # -t端累计偏离

    if abs(head_dev - tail_dev) * 1000 < END_DEV_AMBIG_MM:
        log.warning(f"[geometric] 两端累计偏离接近"
                      f"(+t端{head_dev*1000:.1f}mm / -t端{tail_dev*1000:.1f}mm)，"
                      f"物体可能对称，保留PCA符号")
        return axis, {"sign_determined": False, "body_radius": body_r,
                      "head_dev_mm": head_dev * 1000, "tail_dev_mm": tail_dev * 1000}

    sign_determined = True
    if tail_dev > head_dev:
        axis = -axis
        log.info(f"[geometric] -t端累计偏离更大({tail_dev*1000:.1f}mm > "
                      f"{head_dev*1000:.1f}mm)，翻转长轴使+a指向头部")
    else:
        log.info(f"[geometric] +t端累计偏离更大({head_dev*1000:.1f}mm > "
                      f"{tail_dev*1000:.1f}mm)，+a已指向头部")
    return axis, {"sign_determined": sign_determined, "body_radius": body_r,
                  "head_dev_mm": head_dev * 1000, "tail_dev_mm": tail_dev * 1000}


# ==================== Step 4: 构造物体系 ====================

def build_object_frame(a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """
    物体系旋转矩阵（列向量）: x=+a(头部), z=+n(上), y=z×x

    Raises:
        RuntimeError: a与n接近平行（手电筒立在桌上），投影退化
    """
    dot = float(a @ n)
    if abs(dot) > AXIS_NORMAL_DEGENERACY_COS:
        raise RuntimeError(
            f"长轴与桌面法向量近平行(|a·n|={abs(dot):.3f})，"
            f"手电筒可能立放，b轴投影退化")
    x = a - dot * n
    x /= np.linalg.norm(x)
    z = n / np.linalg.norm(n)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


# ==================== 完整流程 ====================

def estimate_flashlight_grasp_pose(
    cloud_cam: np.ndarray,
    template_aligned_cam: np.ndarray,
    T_base_cam: np.ndarray,
    save_dir: Optional[Path] = None,
) -> dict:
    """
    从场景点云（camera系，含少量桌面）直接估计手电筒TCP位姿。

    Args:
        cloud_cam: (N,3) 预处理后的场景点云（camera光学系）
        template_aligned_cam: (M,3) 已配准到当前场景的模板点云
            （camera光学系，仅用于分割mask，其位姿不参与抓取计算）
        T_base_cam: (4,4) camera → base 变换
        save_dir: 中间结果保存目录（可选）

    Returns:
        dict:
          T_base_tcp    最终TCP位姿(base系)
          T_base_obj    物体系位姿(base系, 原点在长轴上)
          axis_base     长轴方向(base系, +指向头部)
          normal_base   桌面法向量(base系)
          center_cam    轴上质心(camera系)
          completed_cam 补全点云(camera系)
          diagnostics   各步中间量
    """
    cloud_cam = np.asarray(cloud_cam, dtype=np.float64)
    template_aligned_cam = np.asarray(template_aligned_cam, dtype=np.float64)
    if cloud_cam.shape[0] < MIN_OBJECT_POINTS:
        raise RuntimeError(f"输入点云过少: {cloud_cam.shape[0]}")

    # 产物随各步完成即更新；异常时把已完成部分存盘，避免中途崩了啥都看不了
    artifacts = {"input_cloud_cam": cloud_cam,
                 "template_aligned_cam": template_aligned_cam}

    try:
        # Step 1: 模板mask分割
        object_cloud, table_cloud, _, mask_info = segment_by_template(
            cloud_cam, template_aligned_cam)
        artifacts["object_cloud_cam"] = object_cloud
        artifacts["table_cloud_cam"] = table_cloud
        if object_cloud.shape[0] < MIN_OBJECT_POINTS:
            raise RuntimeError(
                f"模板mask后物体点云过少: {object_cloud.shape[0]}，"
                f"模板配准可能失败")

        # Step 2: 桌面平面拟合
        if table_cloud.shape[0] >= MIN_TABLE_POINTS:
            n_cam, d_plane, plane_info = fit_table_plane(table_cloud)
            if plane_info["plane_residual_mean_mm"] > 3.0:
                log.warning("[geometric] 桌面拟合残差偏大，"
                              "桌面点可能混入物体点")
            # Step 3: 剔除物体点中贴近桌面的接触带
            contact = np.abs(object_cloud @ n_cam + d_plane)
            kept = contact > CONTACT_REMOVE_DIST
            if kept.sum() >= MIN_OBJECT_POINTS:
                log.info(f"[geometric] 接触带剔除: "
                              f"{len(object_cloud)-int(kept.sum())}点, "
                              f"剩余{int(kept.sum())}点")
                object_cloud = object_cloud[kept]
                artifacts["object_cloud_cam"] = object_cloud
        else:
            # 桌面点不足时fallback: base +z在camera系下的方向
            n_cam = T_base_cam[:3, :3].T @ np.array([0.0, 0.0, 1.0])
            n_cam /= np.linalg.norm(n_cam)
            plane_info = {"plane_point_count": int(table_cloud.shape[0]),
                          "plane_residual_mean_mm": None}
            log.warning(f"[geometric] 桌面点不足({table_cloud.shape[0]})，"
                      "使用base +z方向作为法向量fallback")

        # Step 4: 长轴拟合（PCA方向 + 散度最小化轴心）+ 反射补全
        axis, center_pca, axis_info = fit_axis(object_cloud)
        completed = complete_cloud(object_cloud, axis, center_pca)
        artifacts["completed_cam"] = completed
        center = completed.mean(axis=0)  # 补全质心，严格在轴上
        log.info(f"[geometric] 长轴(camera系): {axis.round(4)}")

        # Step 5: 头尾判定（端部偏离判据）
        t_centers, radii = radius_profile(completed, axis, center)
        axis, sign_info = orient_axis_by_end_deviation(axis, t_centers, radii)

        # Step 6: 物体系（camera系下构造）
        R_cam_obj = build_object_frame(axis, n_cam)
        T_cam_obj = np.eye(4)
        T_cam_obj[:3, :3] = R_cam_obj
        T_cam_obj[:3, 3] = center

        # Step 7: TCP位姿
        T_obj_tcp = np.eye(4)
        T_obj_tcp[:3, :3] = R_OBJ_TCP
        T_obj_tcp[:3, 3] = TCP_OFFSET_OBJ

        T_base_obj = T_base_cam @ T_cam_obj
        T_base_tcp = T_base_obj @ T_obj_tcp

        # base系诊断量
        R_base_cam = T_base_cam[:3, :3]
        axis_base = R_base_cam @ axis
        normal_base = R_base_cam @ n_cam

        length = float(2 * np.abs(t_centers).max()) if len(t_centers) else 0.0
        if len(radii):
            log.info(f"[geometric] 长轴长度≈{length*100:.1f}cm, "
                          f"半径范围≈[{radii.min()*100:.1f}, {radii.max()*100:.1f}]cm")
        log.info(f"[geometric] 头尾判定: {sign_info}")
        log.info(f"[geometric] T_base_tcp:\n{T_base_tcp.round(4)}")

        artifacts.update({
            "T_base_tcp": T_base_tcp,
            "T_base_obj": T_base_obj,
            "axis_base": axis_base,
            "normal_base": normal_base,
            "center_cam": center,
            "diagnostics": {
                **mask_info,
                **plane_info,
                **axis_info,
                **sign_info,
                "t_centers": t_centers,
                "radii": radii,
                "axis_normal_dot": float(axis @ n_cam),
            },
        })
        if save_dir is not None:
            _save_results(artifacts, Path(save_dir))
        return artifacts
    except Exception as exc:
        log.error(f"[geometric] 估计失败（{exc}），已完成步骤的中间结果仍会保存")
        if save_dir is not None:
            try:
                _save_results(artifacts, Path(save_dir), error=str(exc))
            except Exception:
                pass
        raise


def _save_results(result: dict, save_dir: Path, error: Optional[str] = None):
    save_dir.mkdir(parents=True, exist_ok=True)

    def _ply(key, color, name):
        points = result.get(key)
        if points is None or len(points) == 0:
            return
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        pcd.paint_uniform_color(color)
        o3d.io.write_point_cloud(str(save_dir / name), pcd)

    _ply("input_cloud_cam", [0.6, 0.6, 0.6], "09_input_cloud_cam.ply")
    _ply("object_cloud_cam", [1, 0, 0], "10_object_cloud_cam.ply")
    _ply("completed_cam", [0, 1, 0], "11_completed_cloud_cam.ply")
    _ply("table_cloud_cam", [0.4, 0.4, 1.0], "11_table_cloud_cam.ply")

    error_path = save_dir / "00_error.txt"
    if error is None:
        error_path.unlink(missing_ok=True)
        poses = [k for k in ("T_base_tcp", "T_base_obj", "axis_base", "normal_base")
                 if k in result]
        if len(poses) == 4:
            np.savez(save_dir / "12_grasp_result.npz", **{k: result[k] for k in poses})
    else:
        error_path.write_text(error + "\n", encoding="utf-8")
    log.info(f"[geometric] 中间结果已保存: {save_dir}"
             + ("（流程未走完，仅部分产物）" if error else ""))
