"""方舟位姿转换与模块零 rospy 依赖冒烟测试。"""
import importlib
import math
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
GO_ARM = ROOT / "Go2/src/go2_arm"
if str(GO_ARM) not in sys.path:
    sys.path.insert(0, str(GO_ARM))

from modules.ros2 import poses  # noqa: E402


class PosesTest(unittest.TestCase):
    def test_xyzrpy_roundtrip(self):
        rng = np.random.default_rng(7)
        for _ in range(30):
            xyz = rng.uniform(-0.5, 0.5, 3)
            rpy = np.array([rng.uniform(-3.0, 3.0), rng.uniform(-1.4, 1.4), rng.uniform(-3.0, 3.0)])
            vec = np.concatenate([xyz, rpy])
            T = poses.xyzrpy_to_matrix(vec)
            back = poses.matrix_to_xyzrpy(T)
            np.testing.assert_allclose(back, vec, atol=1e-12)

    def test_gimbal_lock_roundtrip_matrix(self):
        for pitch in (math.pi / 2, -math.pi / 2):
            T = poses.xyzrpy_to_matrix([0.1, -0.2, 0.3, 0.4, pitch, -0.7])
            T_back = poses.xyzrpy_to_matrix(poses.matrix_to_xyzrpy(T))
            np.testing.assert_allclose(T_back, T, atol=1e-12)

    def test_quat_matches_cpp_formula(self):
        # 对拍 go2_grasp.cpp 的 toEndPos 四元数→rpy 公式
        rng = np.random.default_rng(42)
        for _ in range(30):
            rpy = np.array([rng.uniform(-3.0, 3.0), rng.uniform(-1.4, 1.4), rng.uniform(-3.0, 3.0)])
            T = poses.xyzrpy_to_matrix([0.2, -0.1, 0.3, *rpy])
            xyzq = poses.matrix_to_xyz_quat(T)
            T2 = poses.xyz_quat_to_matrix(xyzq)
            np.testing.assert_allclose(T2, T, atol=1e-12)
            qx, qy, qz, qw = xyzq[3:]
            pitch = -math.asin(max(-1.0, min(1.0, 2.0 * (qx * qz - qy * qw))))
            roll = math.atan2(2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy))
            yaw = math.atan2(2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qy * qy + qz * qz))
            np.testing.assert_allclose([roll, pitch, yaw], rpy, atol=1e-12)


class NoRospySmokeTest(unittest.TestCase):
    def test_no_rospy_in_modules(self):
        offenders = []
        for path in (GO_ARM / "modules").rglob("*.py"):
            if "rospy" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(ROOT)))
        self.assertEqual(offenders, [], "modules/ 下不应残留 rospy 引用")

    def test_pure_modules_importable(self):
        for mod in (
            "modules",
            "modules.config",
            "modules.pointcloud_extractor",
            "modules.run_logger",
            "modules.arm.kinematics",
            "modules.arm.trajectory",
            "modules.arm.executor",
            "modules.arm.drag_teach",
            "modules.pose_estimate.types",
            "modules.pose_estimate.teach",
            "modules.ros2.poses",
        ):
            importlib.import_module(mod)


if __name__ == "__main__":
    unittest.main()
