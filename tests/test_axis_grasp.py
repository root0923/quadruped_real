"""几何法 axis_grasp 回归测试：物体系 z 轴取 base +z，不拟合桌面（合成点云，无 ROS）。"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GO_ARM = ROOT / "Go2/src/go2_arm"
if str(GO_ARM) not in sys.path:
    sys.path.insert(0, str(GO_ARM))

from modules import config as cfg  # noqa: E402
from modules.geometric import axis_grasp as ag  # noqa: E402

R_BODY, R_HEAD = 0.014, 0.018   # 筒身 / 灯头半径（米）
L_BODY, L_HEAD = 0.120, 0.030   # 筒身 / 灯头长度（米）
L_TOTAL = L_BODY + L_HEAD
ARC_HALF_DEG = 100.0            # 模板和可见表面只覆盖自上方起 ±100° 的圆弧，底面没有
NOISE_M = 0.0003


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def make_transform(rotation, xyz):
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = xyz
    return T


def camera_pose(position, target, roll=0.0):
    """camera 光学系（x 右、y 下、z 前）在 base 系下的位姿。"""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return make_transform(np.column_stack([right, down, fwd]) @ rot_z(roll), position)


def object_side_points(n, rng):
    """物体侧面点（物体系：x=长轴、原点在物体正中、灯头在 +x、z 朝上）。"""
    x = rng.uniform(-L_TOTAL / 2, L_TOTAL / 2, n)
    r = np.where(x > L_TOTAL / 2 - L_HEAD, R_HEAD, R_BODY)
    theta = np.deg2rad(rng.uniform(-ARC_HALF_DEG, ARC_HALF_DEG, n))
    return np.column_stack([x, r * np.sin(theta), r * np.cos(theta)]) \
        + rng.normal(0.0, NOISE_M, (n, 3))


def flat_table(center, n, rng):
    x = rng.uniform(center[0] - 0.10, center[0] + 0.10, n)
    y = rng.uniform(center[1] - 0.08, center[1] + 0.08, n)
    return np.column_stack([x, y, rng.normal(0.0, NOISE_M, n)])


def tilted_table(center, n, rng):
    """绕 base y 轴倾斜 8° 的桌面，倾斜后穿物体正下方 z=0 的点。"""
    pts = flat_table(center, n, rng)
    return (pts - [center[0], 0.0, 0.0]) @ rot_y(np.deg2rad(8.0)).T + [center[0], 0.0, 0.0]


class AxisGraspTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(7)
        cls.center = np.array([0.30, 0.02, 0.018])
        cls.template_local = object_side_points(8000, cls.rng)
        cls.object_local = object_side_points(4000, cls.rng)
        cls.T_lying = make_transform(np.eye(3), cls.center)
        cls.T_base_cam = camera_pose(cls.center + [0.10, 0.0, 0.25], cls.center,
                                     roll=np.deg2rad(30.0))
        cls.T_cam_base = np.linalg.inv(cls.T_base_cam)

    def _to_cam(self, points_base):
        return points_base @ self.T_cam_base[:3, :3].T + self.T_cam_base[:3, 3]

    def run_estimator(self, T_base_obj, clutter, save_dir=None):
        T_cam_obj = self.T_cam_base @ T_base_obj
        scene = self.object_local @ T_cam_obj[:3, :3].T + T_cam_obj[:3, 3]
        if clutter is not None:
            scene = np.vstack([scene, self._to_cam(clutter(self.center, 6000, self.rng))])
        template = self.template_local @ T_cam_obj[:3, :3].T + T_cam_obj[:3, 3]
        return ag.estimate_flashlight_grasp_pose(scene, template, self.T_base_cam,
                                                 save_dir=save_dir)

    def test_lying_object_frame_and_center(self):
        res = self.run_estimator(self.T_lying, flat_table)
        diag = res["diagnostics"]
        T_base_obj = res["T_base_obj"]

        self.assertEqual(diag["sign_determined"], True)
        axis_base = res["axis_base"] * np.sign(res["axis_base"][0])
        # PCA 方向对"灯头更粗"的物体有约 1° 的固定仰角，这里只要求方向大致对
        np.testing.assert_allclose(axis_base, [1.0, 0.0, 0.0], atol=0.03)
        # 物体系 x = 长轴的水平投影，z = base +z
        proj = axis_base.copy()
        proj[2] = 0.0
        proj /= np.linalg.norm(proj)
        np.testing.assert_allclose(T_base_obj[:3, 0], proj, atol=1e-12)
        np.testing.assert_allclose(T_base_obj[:3, 2], [0.0, 0.0, 1.0], atol=1e-12)

        err = T_base_obj[:3, 3] - self.center
        self.assertLess(np.linalg.norm(err[1:]), 0.0015, f"轴心横向偏差 {err[1:]}")
        self.assertLess(abs(err[0]), 0.005, f"抓取中心轴向偏差 {err[0]}")

        T_obj_tcp = make_transform(ag.R_OBJ_TCP, ag.TCP_OFFSET_OBJ)
        np.testing.assert_allclose(res["T_base_tcp"], T_base_obj @ T_obj_tcp, atol=1e-12)

    def test_points_outside_object_do_not_matter(self):
        flat = self.run_estimator(self.T_lying, flat_table)
        tilted = self.run_estimator(self.T_lying, tilted_table)
        none = self.run_estimator(self.T_lying, None)
        self.assertEqual(flat["diagnostics"]["object_point_count"],
                         none["diagnostics"]["object_point_count"])
        self.assertEqual(tilted["diagnostics"]["object_point_count"],
                         none["diagnostics"]["object_point_count"])
        np.testing.assert_allclose(flat["T_base_tcp"], none["T_base_tcp"], atol=1e-12)
        np.testing.assert_allclose(tilted["T_base_tcp"], none["T_base_tcp"], atol=1e-12)
        np.testing.assert_allclose(tilted["T_base_obj"][:3, 2], [0.0, 0.0, 1.0], atol=1e-12)

    def test_object_on_slope_gets_horizontal_projection(self):
        """物体躺在斜面上：z 仍是 base +z，x 是长轴的水平投影（夹角由示教修正吸收）。"""
        slope = np.deg2rad(8.0)
        res = self.run_estimator(make_transform(rot_y(slope), self.center), None)
        np.testing.assert_allclose(res["T_base_obj"][:3, 2], [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(res["T_base_obj"][:3, 0], [1.0, 0.0, 0.0], atol=0.02)
        self.assertAlmostEqual(abs(res["axis_base"][2]), np.sin(slope), delta=0.02)

    def test_standing_object_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "立放"):
                self.run_estimator(make_transform(rot_y(np.deg2rad(90.0)), self.center),
                                   flat_table, save_dir=Path(tmp))
            self.assertTrue((Path(tmp) / "00_error.txt").exists())
            self.assertFalse((Path(tmp) / "12_grasp_result.npz").exists())

    def test_no_table_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self.run_estimator(self.T_lying, flat_table, save_dir=Path(tmp))
            names = sorted(p.name for p in Path(tmp).iterdir())
            saved = sorted(np.load(Path(tmp) / "12_grasp_result.npz").files)
        self.assertEqual(names, ["09_input_cloud_cam.ply", "10_object_cloud_cam.ply",
                                 "12_grasp_result.npz"])
        self.assertEqual(saved, ["T_base_obj", "T_base_tcp", "axis_base"])
        for key in ("normal_base", "table_cloud_cam"):
            self.assertNotIn(key, res)
        for key in ("plane_point_count", "plane_residual_mean_mm", "table_point_count"):
            self.assertNotIn(key, res["diagnostics"])

    def test_table_params_are_gone(self):
        geo = cfg.geometric_settings(cfg.load())
        for key in ("template_table_dist", "min_table_points", "contact_remove_dist"):
            self.assertNotIn(key, geo)
        self.assertIn("template_obj_dist", geo)


if __name__ == "__main__":
    unittest.main()
