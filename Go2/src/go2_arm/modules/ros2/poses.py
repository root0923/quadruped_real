"""方舟位姿格式的转换。全仓库只在这里出现方舟的约定。

方舟控制器收发的末端位姿 end_pos 是 [x, y, z, roll, pitch, yaw]，位置单位米、姿态弧度。
坐标原点在"所有关节为 0 时的法兰"位置，坐标轴方向与臂基座一致。
全链路一律用这个坐标系，不做任何换算（与 manip_ws 对 RealMan 的做法相同）。

姿态按 ZYX 内旋：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)（已直接链接 libarx_x5_src.so 的
arx::solve::Xyzrpy2Isometry / Isometry2Xyzrpy 实测验证，与 manip_ws 的 RealMan 约定一致）。
"""
import numpy as np

# RViz 显示用的坐标系名（没有 TF，RViz 的 Fixed Frame 设成它即可）
ARX_FRAME_ID = "x5_frame"


def xyzrpy_to_matrix(xyzrpy):
    """[x, y, z, roll, pitch, yaw] → 4×4 齐次矩阵。"""
    x, y, z, roll, pitch, yaw = (float(v) for v in xyzrpy)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])
    T[:3, 3] = [x, y, z]
    return T


def matrix_to_xyzrpy(T):
    """4×4 齐次矩阵 → [x, y, z, roll, pitch, yaw]。"""
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    if abs(pitch) < np.pi / 2 - 1e-9:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        # 俯仰 ±90° 万向锁：roll 取 0，全部转角并到 yaw
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    return np.array([T[0, 3], T[1, 3], T[2, 3], roll, pitch, yaw], dtype=np.float64)


def matrix_to_xyz_quat(T):
    """4×4 齐次矩阵 → [x, y, z, qx, qy, qz, qw]。"""
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    q = np.empty(4)
    k = int(np.argmax(np.diag(R)))
    if float(np.trace(R)) > float(R[k, k]):
        s = 2.0 * np.sqrt(1.0 + float(np.trace(R)))
        q[3] = 0.25 * s
        q[:3] = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / s
    else:
        j, i = (k + 1) % 3, (k + 2) % 3
        s = 2.0 * np.sqrt(1.0 + 2.0 * float(R[k, k]) - float(np.trace(R)))
        q[k] = 0.25 * s
        q[j] = (R[k, j] + R[j, k]) / s
        q[i] = (R[k, i] + R[i, k]) / s
        q[3] = (R[i, j] - R[j, i]) / s
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def xyz_quat_to_matrix(xyzq):
    """[x, y, z, qx, qy, qz, qw] → 4×4 齐次矩阵（四元数归一化）。"""
    x, y, z, qx, qy, qz, qw = (float(v) for v in xyzq)
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        raise ValueError("四元数模长为 0")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])
    T[:3, 3] = [x, y, z]
    return T


def pose_distance(Ta, Tb):
    """两个位姿的位置差（米）和相对旋转角（弧度）。"""
    Ta = np.asarray(Ta, dtype=np.float64)
    Tb = np.asarray(Tb, dtype=np.float64)
    dp = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    cos = (np.trace(Ta[:3, :3].T @ Tb[:3, :3]) - 1.0) / 2.0
    return dp, float(np.arccos(np.clip(cos, -1.0, 1.0)))
