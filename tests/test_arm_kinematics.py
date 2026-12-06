import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Go2/src/go2_arm"))

from modules.arm import kinematics as ak  # noqa: E402

X5_URDF = ROOT / "ARX_X5/py/arx_x5_python/bimanual/script/x5.urdf"
# 官方 README 的软件限位；URDF 里的 ±10 没有参考价值
X5_LIMITS = np.array([[-1.57, 1.57], [-0.1, 3.6], [-0.1, 3.0],
                      [-1.29, 1.29], [-1.48, 1.48], [-1.74, 1.74]])

SYNTHETIC_URDF = """<robot name="t">
  <link name="root"/><link name="a"/><link name="b"/><link name="c"/>
  <link name="d"/><link name="tip"/>
  <joint name="f0" type="fixed"><origin xyz="0.1 0.2 0.3" rpy="0.3 -0.2 0.5"/>
    <parent link="root"/><child link="a"/></joint>
  <joint name="j1" type="revolute"><origin xyz="0 0 0.1" rpy="0 0 0.3"/>
    <parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="f1" type="fixed"><origin xyz="0.2 0 0" rpy="0 0.4 0"/>
    <parent link="b"/><child link="c"/></joint>
  <joint name="j2" type="revolute"><origin xyz="0.05 0 0.02" rpy="-1.5708 0 0"/>
    <parent link="c"/><child link="d"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
  <joint name="f2" type="fixed"><origin xyz="0 0 0.1" rpy="0 0 1.2"/>
    <parent link="d"/><child link="tip"/></joint>
</robot>"""


def random_rotation(rng):
    return Rotation.from_rotvec(rng.uniform(-1.0, 1.0, 3) / np.linalg.norm(rng.uniform(-1, 1, 3))
                                * rng.uniform(0.0, np.pi)).as_matrix()


def bruteforce_fk(q1, q2):
    """直接按 URDF 链逐个关节相乘，独立于被测实现。"""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()
    T[:3, 3] = [0.1, 0.2, 0.3]
    chain = [([0, 0, 0.1], [0, 0, 0.3], "z", q1), ([0.2, 0, 0], [0, 0.4, 0], None, 0.0),
             ([0.05, 0, 0.02], [-1.5708, 0, 0], "y", q2), ([0, 0, 0.1], [0, 0, 1.2], None, 0.0)]
    for xyz, rpy, axis, angle in chain:
        O = np.eye(4)
        O[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        O[:3, 3] = xyz
        T = T @ O
        if axis is not None:
            vec = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[axis]
            T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(np.array(vec) * angle).as_matrix()
    return T


class RotationHelpersTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(0)

    def test_rpy_matches_scipy(self):
        for _ in range(200):
            rpy = self.rng.uniform(-np.pi, np.pi, 3)
            np.testing.assert_allclose(ak.rpy_to_matrix(rpy),
                                       Rotation.from_euler("xyz", rpy).as_matrix(), atol=1e-12)

    def test_quaternion_matches_scipy(self):
        for _ in range(200):
            xyzw = self.rng.normal(size=4) * self.rng.uniform(0.2, 5.0)
            np.testing.assert_allclose(ak.quaternion_xyzw_to_matrix(xyzw),
                                       Rotation.from_quat(xyzw).as_matrix(), atol=1e-12)
        with self.assertRaises(ValueError):
            ak.quaternion_xyzw_to_matrix([0, 0, 0, 0])

    def test_matrix_to_quaternion_matches_scipy(self):
        cases = [np.eye(3), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0])]
        for _ in range(200):
            cases.append(random_rotation(self.rng))
        for angle in (1e-12, 1e-6, np.pi - 1e-9):
            cases.append(Rotation.from_rotvec([angle / math.sqrt(3)] * 3).as_matrix())
        for R in cases:
            q = ak.matrix_to_quaternion_xyzw(R)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=12)
            np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), R, atol=1e-12)
            expected = Rotation.from_matrix(R).as_quat()
            np.testing.assert_allclose(np.abs(q), np.abs(expected), atol=1e-9)

    def test_rotation_vector_roundtrips_including_pi(self):
        cases = [np.eye(3)]
        for angle in (1e-9, 0.5, 3.0, np.pi - 1e-9, np.pi):
            axis = self.rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            cases.append(Rotation.from_rotvec(axis * angle).as_matrix())
        for _ in range(200):
            cases.append(random_rotation(self.rng))
        for R in cases:
            rv = ak.rotation_vector(R)
            np.testing.assert_allclose(Rotation.from_rotvec(rv).as_matrix(), R, atol=1e-9)
            if np.linalg.norm(rv) < np.pi - 1e-6:
                np.testing.assert_allclose(rv, Rotation.from_matrix(R).as_rotvec(), atol=1e-9)


class X5ChainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chain = ak.Chain.from_urdf(X5_URDF, "link6", root_link="base_link")
        cls.rng = np.random.RandomState(1)

    def random_q(self, inset=0.0):
        lo, hi = X5_LIMITS[:, 0] + inset, X5_LIMITS[:, 1] - inset
        return lo + self.rng.uniform(0.0, 1.0, 6) * (hi - lo)

    def test_chain_layout_and_zero_pose(self):
        self.assertEqual(self.chain.joint_names, ["joint%d" % i for i in range(1, 7)])
        np.testing.assert_allclose(self.chain.tip_offset, np.eye(4), atol=1e-12)
        # 零位时各关节原点逐级累加得到的结果，手算：臂沿 +x 伸直。
        # URDF 里写的是 -3.1416 而不是 -π，所以旋转部分有 1e-5 量级的残差。
        expected = np.array([[1, 0, 0, 0.0952], [0, 1, 0, 0.001],
                             [0, 0, 1, 0.1565], [0, 0, 0, 1]])
        np.testing.assert_allclose(self.chain.fk(np.zeros(6)), expected, atol=2e-5)

    def test_jacobian_matches_finite_differences(self):
        eps = 1e-6
        for _ in range(20):
            q = self.random_q(inset=0.2)
            J = self.chain.jacobian(q)
            T = self.chain.fk(q)
            for i in range(6):
                step = np.zeros(6)
                step[i] = eps
                Tp, Tm = self.chain.fk(q + step), self.chain.fk(q - step)
                np.testing.assert_allclose(J[:3, i], (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps), atol=1e-6)
                dR = Tp[:3, :3] @ Tm[:3, :3].T
                np.testing.assert_allclose(J[3:, i], ak.rotation_vector(dR) / (2 * eps), atol=1e-6)
            # link6 原点就在 joint6 轴上：末轴只产生角速度，方向是 link6 的 x 轴
            np.testing.assert_allclose(J[:3, 5], 0.0, atol=1e-12)
            np.testing.assert_allclose(J[3:, 5], T[:3, 0], atol=1e-12)

    def test_ik_recovers_seed_branch(self):
        for _ in range(50):
            q_true = self.random_q(inset=0.25)
            seed = np.clip(q_true + self.rng.normal(0.0, 0.1, 6), X5_LIMITS[:, 0], X5_LIMITS[:, 1])
            q_sol = self.chain.ik(self.chain.fk(q_true), seed, X5_LIMITS)
            T_true, T_sol = self.chain.fk(q_true), self.chain.fk(q_sol)
            self.assertLessEqual(np.linalg.norm(T_sol[:3, 3] - T_true[:3, 3]), 1e-4)
            self.assertLessEqual(np.linalg.norm(ak.rotation_vector(
                T_true[:3, :3] @ T_sol[:3, :3].T)), 1e-3)
            # 肘部接近伸直时逆解条件数变差，关节误差比笛卡尔误差放大，只保证同一分支
            self.assertLessEqual(np.linalg.norm(q_sol - q_true), 0.05)

    def test_ik_solution_stays_in_limits_from_far_seed(self):
        reached = 0
        for _ in range(50):
            q_true = self.random_q(inset=0.4)
            seed = self.random_q()
            try:
                q_sol = self.chain.ik(self.chain.fk(q_true), seed, X5_LIMITS)
            except ak.IKError:
                continue
            reached += 1
            self.assertTrue(np.all(q_sol >= X5_LIMITS[:, 0] - 1e-12))
            self.assertTrue(np.all(q_sol <= X5_LIMITS[:, 1] + 1e-12))
            T_err = self.chain.fk(q_sol)
            self.assertLessEqual(np.linalg.norm(T_err[:3, 3] - self.chain.fk(q_true)[:3, 3]), 1e-3)
            self.assertLessEqual(np.linalg.norm(ak.rotation_vector(
                self.chain.fk(q_true)[:3, :3] @ T_err[:3, :3].T)), 1e-2)
        self.assertGreater(reached, 30)

    def test_ik_fails_loudly_when_unreachable_or_blocked(self):
        q_seed = np.array([0.0, 1.2, 1.2, 0.0, 0.0, 0.0])
        T = self.chain.fk(q_seed)
        far = T.copy()
        far[:3, 3] += [2.0, 0.0, 0.0]
        with self.assertRaises(ak.IKError):
            self.chain.ik(far, q_seed, X5_LIMITS)
        # 位姿本身可达，但把 joint1 限到另一侧后无解
        blocked_limits = X5_LIMITS.copy()
        blocked_limits[0] = [0.3, 1.57]
        with self.assertRaises(ak.IKError):
            self.chain.ik(self.chain.fk([-0.5, 1.2, 1.2, 0.0, 0.0, 0.0]), q_seed, blocked_limits)
        with self.assertRaises(ValueError):
            self.chain.ik(T, q_seed, X5_LIMITS[:4])

    def test_ik_through_tool_transform(self):
        q_true = np.array([0.3, 1.4, 1.1, -0.4, 0.5, 0.2])
        T_flange_ee = ak.make_transform(ak.rpy_to_matrix([0.0, 0.9, 0.0]), [0.0, 0.0, 0.12])
        T_ee_target = self.chain.fk(q_true) @ T_flange_ee
        q_sol = self.chain.ik(T_ee_target @ ak.invert_transform(T_flange_ee),
                              np.zeros(6), X5_LIMITS)
        np.testing.assert_allclose(q_sol, q_true, atol=1e-3)


class FixedJointFoldingTest(unittest.TestCase):
    def test_fixed_joints_fold_into_movable_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "chain.urdf"
            path.write_text(SYNTHETIC_URDF, encoding="utf-8")
            chain = ak.Chain.from_urdf(path, "tip", root_link="root")
            self.assertEqual(chain.joint_names, ["j1", "j2"])
            for q1, q2 in ((0.0, 0.0), (0.3, -0.7), (-1.0, 0.4)):
                np.testing.assert_allclose(chain.fk([q1, q2]), bruteforce_fk(q1, q2), atol=1e-12)
            eps = 1e-6
            J = chain.jacobian([0.3, -0.7])
            for i in range(2):
                step = np.zeros(2)
                step[i] = eps
                Tp, Tm = chain.fk([0.3, -0.7] + step), chain.fk([0.3, -0.7] - step)
                np.testing.assert_allclose(J[:3, i], (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps), atol=1e-6)
            with self.assertRaises(ValueError):
                ak.Chain.from_urdf(path, "tip", root_link="a")
            with self.assertRaises(ValueError):  # root 到 a 之间没有可动关节
                ak.Chain.from_urdf(path, "a", root_link="root")


if __name__ == "__main__":
    unittest.main()
