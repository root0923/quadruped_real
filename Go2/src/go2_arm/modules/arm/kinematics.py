"""X5 串链运动学：从 URDF 建链，正运动学、雅可比、阻尼最小二乘逆解（只依赖 numpy）。"""
import math
import xml.etree.ElementTree as ET

import numpy as np


class IKError(RuntimeError):
    """逆解不收敛（目标不可达或被关节限位挡住）。"""


def rpy_to_matrix(rpy):
    """URDF 的 rpy 是绕固定轴 x→y→z 依次转动：R = Rz(yaw)·Ry(pitch)·Rx(roll)。"""
    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def quaternion_xyzw_to_matrix(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        raise ValueError("quaternion norm is zero")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def make_transform(R=None, p=(0.0, 0.0, 0.0)):
    T = np.eye(4, dtype=np.float64)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = p
    return T


def matrix_to_quaternion_xyzw(R):
    """旋转矩阵 → 单位四元数 [x, y, z, w]；按对角元最大的一支来算，避免除以小数。"""
    q = np.empty(4)
    k = int(np.argmax(np.diag(R)))
    if float(np.trace(R)) > float(R[k, k]):
        s = 2.0 * math.sqrt(1.0 + float(np.trace(R)))
        q[3] = 0.25 * s
        q[:3] = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / s
    else:
        j, i = (k + 1) % 3, (k + 2) % 3
        s = 2.0 * math.sqrt(1.0 + 2.0 * float(R[k, k]) - float(np.trace(R)))
        q[k] = 0.25 * s
        q[j] = (R[k, j] + R[j, k]) / s
        q[i] = (R[k, i] + R[i, k]) / s
        q[3] = (R[i, j] - R[j, i]) / s
    return q


def invert_transform(T):
    R = T[:3, :3]
    return make_transform(R.T, -R.T @ T[:3, 3])


def rotation_vector(R):
    """旋转矩阵 → 旋转向量（轴 × 角）。"""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sin_theta = 0.5 * float(np.linalg.norm(v))
    cos_theta = 0.5 * (float(np.trace(R)) - 1.0)
    if sin_theta > 1e-7:
        return math.atan2(sin_theta, cos_theta) * v / (2.0 * sin_theta)
    if cos_theta > 0.0:
        return 0.5 * v
    # θ≈π 时反对称部分消失，转轴从 (R+I)/2 = a·aᵀ 取对角元最大的一列
    A = 0.5 * (R + np.eye(3))
    k = int(np.argmax(np.diag(A)))
    if A[k, k] <= 0.0:
        return np.zeros(3)
    return math.pi * A[:, k] / math.sqrt(A[k, k])


def _floats(text, count, what):
    values = [float(v) for v in text.split()]
    if len(values) != count:
        raise ValueError("%s: expected %d values, got %r" % (what, count, text))
    return values


def _origin_transform(joint):
    origin = joint.find("origin")
    xyz = np.zeros(3)
    rpy = np.zeros(3)
    if origin is not None:
        if origin.get("xyz"):
            xyz = _floats(origin.get("xyz"), 3, "joint %s origin xyz" % joint.get("name"))
        if origin.get("rpy"):
            rpy = _floats(origin.get("rpy"), 3, "joint %s origin rpy" % joint.get("name"))
    return make_transform(rpy_to_matrix(rpy), xyz)


def _joint_axis(joint):
    axis_el = joint.find("axis")
    if axis_el is None or not axis_el.get("xyz"):
        return np.array([1.0, 0.0, 0.0])
    axis = np.array(_floats(axis_el.get("xyz"), 3, "joint %s axis" % joint.get("name")))
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        raise ValueError("joint %s: axis has zero length" % joint.get("name"))
    return axis / norm


def _axis_rotation(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ])


class Joint:
    __slots__ = ("name", "origin", "axis")

    def __init__(self, name, origin, axis):
        self.name = name
        self.origin = origin
        self.axis = axis


class Chain:
    def __init__(self, joints, tip_offset, root_link, tip_link):
        self.joints = list(joints)
        self.tip_offset = tip_offset
        self.root_link = root_link
        self.tip_link = tip_link

    @property
    def dof(self):
        return len(self.joints)

    @property
    def joint_names(self):
        return [j.name for j in self.joints]

    @classmethod
    def from_urdf(cls, urdf_path, tip_link, root_link=None):
        """root 到 tip_link 的可动关节串。

        可动关节之前的 fixed 关节折进它的 origin；最后一个可动关节之后的 fixed
        关节是绕不开的（转轴不经过它们），单独存成 tip_offset。
        """
        robot = ET.parse(str(urdf_path)).getroot()
        by_child = {}
        for joint in robot.findall("joint"):
            child = joint.find("child").get("link")
            if child in by_child:
                raise ValueError("link %s has two parent joints" % child)
            by_child[child] = joint

        link, seen = tip_link, set()
        reversed_chain = []
        while link in by_child:
            if link in seen:
                raise ValueError("joint loop at link %s" % link)
            seen.add(link)
            joint = by_child[link]
            reversed_chain.append(joint)
            link = joint.find("parent").get("link")
        if root_link is not None and link != root_link:
            raise ValueError("chain root is %s, expected %s" % (link, root_link))

        joints, pending = [], np.eye(4)
        for joint in reversed(reversed_chain):
            origin = _origin_transform(joint)
            jtype = joint.get("type")
            if jtype == "fixed":
                pending = pending @ origin
            elif jtype in ("revolute", "continuous"):
                joints.append(Joint(joint.get("name"), pending @ origin, _joint_axis(joint)))
                pending = np.eye(4)
            else:
                raise ValueError("unsupported joint type %r in arm chain" % jtype)

        if not joints:
            raise ValueError("no movable joint between %s and %s" % (link, tip_link))
        return cls(joints, pending, link, tip_link)

    def frames(self, q):
        """返回 (末端位姿, 各关节原点位置 (n,3), 各关节轴方向 (n,3))，均在链基座系下。"""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        if q.shape[0] != self.dof:
            raise ValueError("expected %d joint values, got %d" % (self.dof, q.shape[0]))
        T = np.eye(4)
        points = np.empty((self.dof, 3))
        axes = np.empty((self.dof, 3))
        for k, joint in enumerate(self.joints):
            T = T @ joint.origin
            R = T[:3, :3]
            points[k] = T[:3, 3]
            axes[k] = R @ joint.axis
            T = make_transform(R @ _axis_rotation(joint.axis, q[k]), T[:3, 3])
        return T @ self.tip_offset, points, axes

    def fk(self, q):
        return self.frames(q)[0]

    def jacobian(self, q):
        T, points, axes = self.frames(q)
        J = np.zeros((6, self.dof))
        J[:3] = np.cross(axes, T[:3, 3] - points).T
        J[3:] = axes.T
        return J

    def ik(self, T_target, q_seed, limits, max_iter=300, pos_tol=1e-4, rot_tol=1e-3,
           damping=0.05, max_step=0.2):
        """从 q_seed 出发的最近逆解；整个过程把 q 夹在 limits 内，不收敛抛 IKError。"""
        limits = np.asarray(limits, dtype=np.float64).reshape(-1, 2)
        if limits.shape[0] != self.dof:
            raise ValueError("limits must have shape (%d, 2)" % self.dof)
        lower, upper = limits[:, 0], limits[:, 1]
        T_target = np.asarray(T_target, dtype=np.float64)
        p_target, R_target = T_target[:3, 3], T_target[:3, :3]

        q = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(-1), lower, upper)
        for _ in range(max_iter):
            T = self.fk(q)
            e_p = p_target - T[:3, 3]
            e_r = rotation_vector(R_target @ T[:3, :3].T)
            if float(np.linalg.norm(e_p)) <= pos_tol and float(np.linalg.norm(e_r)) <= rot_tol:
                return q
            J = self.jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + damping * damping * np.eye(6),
                                       np.concatenate((e_p, e_r)))
            step = float(np.linalg.norm(dq))
            if step > max_step:
                dq *= max_step / step
            q = np.clip(q + dq, lower, upper)

        T = self.fk(q)
        raise IKError("IK 未收敛：位置误差 %.4f m，姿态误差 %.4f rad，q=%s"
                      % (float(np.linalg.norm(p_target - T[:3, 3])),
                         float(np.linalg.norm(rotation_vector(R_target @ T[:3, :3].T))),
                         np.array2string(q, precision=3)))
