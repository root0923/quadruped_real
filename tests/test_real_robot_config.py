"""modules/config.py（config/go_arm.yaml 的加载与校验）测试。"""
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Go2/src/go2_arm"))

from modules import config as rrc  # noqa: E402
from modules.config import ConfigError  # noqa: E402

YAML_PATH = ROOT / "Go2/src/go2_arm/config/go_arm.yaml"


def shipped():
    return yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))


def with_empty_calibration():
    cfg = shipped()
    cfg["pick_and_place_node"]["home_pose"] = []
    cfg["hand_eye"]["t_flange_cam"] = []
    return cfg


def with_arm_overrides(**overrides):
    cfg = shipped()
    cfg["arm"].update(overrides)
    return cfg


class ShippedYamlTest(unittest.TestCase):
    def test_loads_and_arm_settings_pass(self):
        settings = rrc.arm_settings(shipped())
        self.assertEqual(settings["arm_type"], 0)
        self.assertEqual(settings["can_port"], "can1")
        self.assertTrue(settings["urdf_path"].is_file(),
                        "官方 X5 仓库的 URDF 应存在: %s" % settings["urdf_path"])
        self.assertTrue(str(settings["urdf_path"]).endswith("x5.urdf"), "2023 版臂应配 x5.urdf")
        np.testing.assert_allclose(settings["joint_limits"][:, 0], [-1.57, -0.1, -0.1, -1.29, -1.48, -1.74])
        # 2023 版夹爪走官方链路的 0~5 刻度
        self.assertEqual(settings["gripper_open_cmd"], 5.0)
        self.assertEqual(settings["gripper_close_cmd"], 1.4)

    def test_shipped_calibration_is_filled(self):
        home = rrc.home_pose(shipped())
        self.assertEqual(len(home), 6)
        self.assertEqual(rrc.stow_pose(shipped()), [0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
        T = rrc.flange_cam_transform(shipped())
        self.assertEqual(T.shape, (4, 4))

    def test_teach_settings_from_shipped(self):
        teach = rrc.teach_settings(shipped())
        self.assertGreater(teach["still_window"], 0.0)
        self.assertGreater(teach["still_pos_tol"], 0.0)
        self.assertGreater(teach["still_rot_tol"], 0.0)
        self.assertGreater(teach["still_timeout"], 0.0)

    def test_grasp_and_geometric_settings_from_shipped(self):
        grasp = rrc.grasp_settings(shipped())
        self.assertEqual(grasp["geometric_objects"], {"手电筒", "手榴弹", "烟雾弹"})
        # 比赛物资只有三种，都走几何法
        self.assertEqual(set(grasp["object_queries"]), {"手电筒", "手榴弹", "烟雾弹"})
        self.assertEqual(grasp["icp_corrections"], {})
        self.assertTrue(str(grasp["templates"]["手电筒"]).endswith("flashlight_template.ply"))
        self.assertIn("手榴弹", grasp["geometric_corrections"])
        # 真机初值不做 z 偏移
        self.assertEqual(set(grasp["z_offset"].values()), {0.0})
        geo = rrc.geometric_settings(shipped())
        np.testing.assert_allclose(geo["r_obj_tcp"], [[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
        self.assertEqual(geo["profile_bins"], 24)

    def test_get_query_for_object_aliases(self):
        query, obj = rrc.get_query_for_object("抓取军用手电筒")
        self.assertEqual(obj, "手电筒")
        self.assertIn("手电筒", query)
        query, obj = rrc.get_query_for_object("抓取手雷")
        self.assertEqual(obj, "手榴弹")

    def test_path_constants_exist(self):
        self.assertTrue(rrc.TEMPLATES_DIR.is_dir())
        self.assertTrue((rrc.TEMPLATES_DIR / "flashlight_template.ply").is_file())
        self.assertTrue(str(rrc.DATA_DIR).endswith("Go2/data/go_arm"))
        self.assertEqual(rrc.ICP_CORRECTIONS_DIR.name, "icp")
        self.assertEqual(rrc.GEOMETRIC_CORRECTIONS_DIR.name, "geometric")


class CalibrationMissingTest(unittest.TestCase):
    def test_unfilled_calibration_refused(self):
        for fn in (rrc.home_pose, rrc.flange_cam_transform):
            with self.assertRaises(ConfigError, msg=fn.__name__) as ctx:
                fn(with_empty_calibration())
            self.assertIn("还没有填", str(ctx.exception))

    def test_error_mentions_the_yaml(self):
        with self.assertRaises(ConfigError) as ctx:
            rrc.home_pose(with_empty_calibration())
        self.assertIn("go_arm.yaml", str(ctx.exception))

    def test_stow_pose_optional_but_checked(self):
        cfg = shipped()
        cfg["pick_and_place_node"]["stow_pose"] = []
        self.assertIsNone(rrc.stow_pose(cfg))
        del cfg["pick_and_place_node"]["stow_pose"]
        self.assertIsNone(rrc.stow_pose(cfg))
        cfg["pick_and_place_node"]["stow_pose"] = [0.0, 0.0, 0.1, 0.0, 1.2, 0.0]
        np.testing.assert_allclose(rrc.stow_pose(cfg), [0.0, 0.0, 0.1, 0.0, 1.2, 0.0])
        cfg["pick_and_place_node"]["stow_pose"] = [0.0, 0.0, 0.1]
        with self.assertRaises(ConfigError):
            rrc.stow_pose(cfg)

    def test_home_pose_valid_and_gimbal_lock_refused(self):
        cfg = shipped()
        cfg["pick_and_place_node"]["home_pose"] = [0.2, 0.0, 0.15, 0.0, 0.4, 0.0]
        self.assertEqual(rrc.home_pose(cfg), [0.2, 0.0, 0.15, 0.0, 0.4, 0.0])

        cfg["pick_and_place_node"]["home_pose"] = [0.2, 0.0, 0.15, 0.0, 1.57, 0.0]
        with self.assertRaises(ConfigError):
            rrc.home_pose(cfg)

        cfg["pick_and_place_node"]["home_pose"] = [0.2, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0]
        with self.assertRaises(ConfigError):
            rrc.home_pose(cfg)


class BadValueTableTest(unittest.TestCase):
    def test_arm_bad_values(self):
        cases = [
            ("limit_margin", 1.3),
            ("arm_type", 1),
            ("arm_type", True),
            ("workspace_max", [-0.20, 0.0, 0.0]),
            ("can_port", ""),
            ("control_rate", 0),
        ]
        for key, bad in cases:
            with self.subTest(key=key, bad=bad):
                with self.assertRaises(ConfigError):
                    rrc.arm_settings(with_arm_overrides(**{key: bad}))

    def test_grasp_bad_values(self):
        cfg = shipped()
        cfg["grasp"]["z_offset"] = {"手榴弹": "-0.02"}
        with self.assertRaises(ConfigError):
            rrc.grasp_settings(cfg)
        cfg = shipped()
        cfg["geometric"]["r_obj_tcp"] = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]
        with self.assertRaises(ConfigError):
            rrc.geometric_settings(cfg)
        cfg = shipped()
        cfg["objects"]["queries"] = {}
        with self.assertRaises(ConfigError):
            rrc.grasp_settings(cfg)

    def test_missing_section_and_key(self):
        cfg = shipped()
        del cfg["grasp"]
        with self.assertRaises(ConfigError):
            rrc.grasp_settings(cfg)
        cfg = shipped()
        del cfg["arm"]["settle_tol"]
        with self.assertRaises(ConfigError):
            rrc.arm_settings(cfg)
        cfg = shipped()
        cfg["teach"]["still_window"] = 0
        with self.assertRaises(ConfigError):
            rrc.teach_settings(cfg)


class FileSelectionTest(unittest.TestCase):
    def test_env_var_selects_file(self):
        old = os.environ.get("GO_ARM_YAML")
        tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        tmp.write(yaml.safe_dump(shipped()))
        tmp.close()
        os.environ["GO_ARM_YAML"] = tmp.name
        try:
            data = rrc.load()
            self.assertEqual(data["arm"]["can_port"], "can1")
        finally:
            if old is None:
                os.environ.pop("GO_ARM_YAML", None)
            else:
                os.environ["GO_ARM_YAML"] = old
            os.unlink(tmp.name)

    def test_bad_yaml_refused(self):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        tmp.write("just a string\n")
        tmp.close()
        with self.assertRaises(ConfigError):
            rrc.load(tmp.name)
        os.unlink(tmp.name)


if __name__ == "__main__":
    unittest.main()
