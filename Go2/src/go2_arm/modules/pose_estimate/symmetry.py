"""
对称性消歧模块

从manip_ws移植，用于解决ICP配准时的180度旋转歧义问题。
细长物体（如手电筒）即使物理上头尾不同，但点云特征可能相似，
导致ICP把头尾搞反。

功能：
1. detect_symmetry_transforms: 检测模板的180度旋转对称性
2. symmetry_candidates: 生成所有对称候选
3. disambiguate_symmetric_grasp: 选择与teach参考最接近的候选
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from pathlib import Path
from typing import List, Union
import open3d as o3d


DEFAULT_SYMMETRY_TOL = 0.005  # 4mm


def load_ply_as_numpy(path: Union[str, Path]) -> np.ndarray:
    """加载PLY文件为numpy数组 (N, 3)"""
    pcd = o3d.io.read_point_cloud(str(path))
    return np.asarray(pcd.points, dtype=np.float64)


def relative_rotation_angle_deg(Ta: np.ndarray, Tb: np.ndarray) -> float:
    """
    计算两个4x4位姿之间的相对旋转角（度）

    Args:
        Ta, Tb: 4x4齐次变换矩阵

    Returns:
        旋转角差异（度）
    """
    Ra = Rotation.from_matrix(np.asarray(Ta)[:3, :3])
    Rb = Rotation.from_matrix(np.asarray(Tb)[:3, :3])
    return float(np.degrees((Ra.inv() * Rb).magnitude()))


def detect_symmetry_transforms(
    points: np.ndarray,
    tol: float = DEFAULT_SYMMETRY_TOL,
) -> List[np.ndarray]:
    """
    检测模板点云的180度旋转对称变换（绕质心主轴）

    对每个主轴x/y/z：把模板绕该轴（过质心）翻180度，若翻转后每个点
    都能在原点云里找到<tol的最近邻（NN自映射），判定该方向对称。

    Args:
        points: (N, 3) 模板点云
        tol: NN自映射平均距离阈值（米），默认4mm

    Returns:
        list[4x4 ndarray]: 对称变换列表（可为空=非对称）
    """
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts.mean(axis=0)
    tree = cKDTree(pts)

    syms = []
    for axis_idx, axis_name in enumerate("xyz"):
        axis = np.zeros(3)
        axis[axis_idx] = 1.0
        R = Rotation.from_rotvec(np.pi * axis).as_matrix()
        S = np.eye(4)
        S[:3, :3] = R
        S[:3, 3] = centroid - R @ centroid

        flipped = (R @ pts.T).T + S[:3, 3]
        dists, _ = tree.query(flipped, k=1)
        coarse = float(dists.mean())
        if coarse >= tol:
            print(f"[symmetry] 绕{axis_name}轴180°: 自映射{coarse*1000:.2f}mm >= {tol*1000:.1f}mm, 非对称")
            continue

        # 精化：使用简单的ICP refine（这里简化处理，直接使用粗配准结果）
        # 完整版应该用open3d的ICP refine
        print(f"[symmetry] 绕{axis_name}轴180°: 自映射{coarse*1000:.2f}mm, 对称")
        syms.append(S)

    return syms


def symmetry_candidates(syms: List[np.ndarray]) -> List[np.ndarray]:
    """
    对称变换列表 -> 候选闭包 {I, S_i, S_i @ S_j}

    两个不同180度旋转的复合是绕第三轴的180度旋转，也在对称群里，
    ICP落进任何一个分支时都可通过候选枚举恢复。

    Args:
        syms: 对称变换列表

    Returns:
        候选变换列表（包含单位矩阵）
    """
    cands = [np.eye(4)]
    cands.extend(syms)
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            cands.append(syms[i] @ syms[j])
    return cands


def disambiguate_symmetric_grasp(
    T_base_grasp: np.ndarray,
    template_path: Union[str, Path],
    T_reference: np.ndarray,
    symmetry_tol: float = DEFAULT_SYMMETRY_TOL,
) -> np.ndarray:
    """
    对称物体消歧：枚举对称候选，选与teach参考旋转角最近的解

    ICP结果可能落在任何一个对称分支（如手电筒头尾翻转差180度），
    单看配准fitness无法区分。这里从模板检测出对称变换集合，
    枚举候选闭包{I, S_i, S_i@S_j}，对T_base_grasp @ S逐个算与
    T_reference的相对旋转角，取最近的。

    Args:
        T_base_grasp: ICP直接输出的抓取位姿 (4x4, base系, 可能在错误分支)
        template_path: ICP模板PLY路径
        T_reference: teach时保存的T_base_grasp (4x4, base系)
        symmetry_tol: 对称检测NN自映射距离阈值（米）

    Returns:
        T_base_grasp_corrected (4x4): 修正到正确分支的位姿
    """
    template_np = load_ply_as_numpy(Path(template_path))
    syms = detect_symmetry_transforms(template_np, tol=symmetry_tol)
    if not syms:
        print("[symmetry] 未检测到对称变换，返回ICP原始解")
        return T_base_grasp

    all_cands = symmetry_candidates(syms)
    cands = all_cands[1:]  # 跳过I（即原始解）
    print(f"\n========== [对称消歧] {len(cands)}个候选分支 ==========")
    best_T, best_ang = T_base_grasp, relative_rotation_angle_deg(T_base_grasp, T_reference)
    best_idx = 0
    print(f"[symmetry] 候选 0 (原始解): 旋转差 {best_ang:.1f}°")
    for i, S in enumerate(cands):
        T_cand = T_base_grasp @ S
        ang = relative_rotation_angle_deg(T_cand, T_reference)
        print(f"[symmetry] 候选 {i+1}: 旋转差 {ang:.1f}°")
        if ang < best_ang:
            best_T, best_ang, best_idx = T_cand, ang, i + 1

    print(f"[symmetry] 选中候选{best_idx}，旋转差 {best_ang:.1f}°")
    if best_ang > 45.0:
        print(f"[symmetry] ⚠️  警告：最优候选与参考夹角仍>{best_ang:.1f}°，ICP可能整体跑飞")

    return best_T
