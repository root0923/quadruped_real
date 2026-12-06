"""drag_teach 拖动示教核心逻辑测试（位姿接口，ROS 无关，全部空跑）。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "Go2/src/go2_arm"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from modules.arm import drag_teach as td  # noqa: E402
from modules.arm import kinematics as ak  # noqa: E402

T_TAUGHT = ak.make_transform(ak.rpy_to_matrix([0.1, 0.3, -0.2]), (0.28, -0.05, 0.12))


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


class CollectLog:
    def __init__(self):
        self.messages = []

    def __call__(self, message):
        self.messages.append(str(message))

    def text(self):
        return "\n".join(self.messages)


class FakeInput:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


class FakePoseArm:
    def __init__(self, T_pose):
        self._T = np.asarray(T_pose, dtype=np.float64).copy()
        self.gripper_widths = []

    def pose(self):
        return self._T.copy()

    def set_gripper_width(self, width):
        self.gripper_widths.append(float(width))


class WobbleArm(FakePoseArm):
    """前 wobble_calls 次反馈带偏移，模拟人手还在拖动。"""

    def __init__(self, T_pose, wobble_calls):
        super().__init__(T_pose)
        self._remaining = wobble_calls

    def pose(self):
        T = self._T.copy()
        if self._remaining > 0:
            self._remaining -= 1
            T[0, 3] += 0.02 * (self._remaining % 3 + 1)
        return T


class ShakyArm(FakePoseArm):
    """反馈持续抖动，永远无法静止。"""

    def __init__(self, T_pose):
        super().__init__(T_pose)
        self.calls = 0

    def pose(self):
        self.calls += 1
        T = self._T.copy()
        T[0, 3] += 0.01 if self.calls % 2 else 0.0
        return T


class TeachDragTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.corrections = {
            "手电筒": self.base / "corrections" / "flashlight_correction.npy",
            "手榴弹": self.base / "corrections" / "grenade_correction.npy",
        }
        self.records_root = self.base / "teach_records"

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, arm=None, answers=None, corrections=None, teach=None, method="icp"):
        clock = Clock()
        log = CollectLog()
        arm = arm if arm is not None else FakePoseArm(T_TAUGHT)
        teach_cfg = {
            "still_window": 0.3,
            "still_pos_tol": 0.002,
            "still_rot_tol": 0.01,
            "still_timeout": 10.0,
        }
        if teach:
            teach_cfg.update(teach)
        teacher = td.DragTeach(
            arm=arm,
            corrections=corrections if corrections is not None else self.corrections,
            records_root=self.records_root,
            gripper={"gripper_max_width": 0.06},
            teach=teach_cfg,
            log=log,
            clock=clock,
            sleep=clock.sleep,
            input_fn=FakeInput(answers if answers is not None else ["", ""]),
            method=method,
        )
        return teacher, arm, clock, log


class FullRunTest(TeachDragTestCase):
    def test_writes_correction_and_gripper(self):
        teacher, arm, clock, log = self.build(answers=["", "o"])
        T_offset = ak.make_transform(ak.rpy_to_matrix([0.0, 0.0, 0.1]), (0.05, 0.0, 0.0))
        T_predict = T_TAUGHT @ T_offset

        T_correction = teacher.run("手电筒", T_predict, "测试来源")

        np.testing.assert_allclose(T_correction, ak.invert_transform(T_offset), atol=1e-12)
        record_dirs = list(self.records_root.glob("手电筒_*"))
        self.assertEqual(len(record_dirs), 1)
        saved = np.load(record_dirs[0] / "correction.npy")
        np.testing.assert_allclose(saved, T_correction, atol=1e-15)
        standard = np.load(self.corrections["手电筒"])
        np.testing.assert_allclose(standard, T_correction, atol=1e-15)
        for name in ("T_predict.npy", "T_taught.npy", "summary.txt", "meta.json"):
            self.assertTrue((record_dirs[0] / name).is_file(), name)
        payload = json.loads((record_dirs[0] / "meta.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(payload["gripper_width"], 0.06)
        self.assertEqual(arm.gripper_widths, [0.06])

    def test_gripper_close_and_skip(self):
        teacher, arm, _, _ = self.build(answers=["", "c"])
        teacher.run("手电筒", np.eye(4), "测试来源")
        self.assertEqual(arm.gripper_widths, [0.0])

        teacher, arm, _, _ = self.build(answers=["", ""])
        teacher.run("手电筒", np.eye(4), "测试来源")
        self.assertEqual(arm.gripper_widths, [])


class StillDetectionTest(TeachDragTestCase):
    def test_waits_for_wobble_to_settle(self):
        teacher, arm, _, _ = self.build(arm=WobbleArm(T_TAUGHT, wobble_calls=40))
        T = teacher.wait_still()
        np.testing.assert_allclose(T, T_TAUGHT, atol=1e-12)
        self.assertEqual(arm._remaining, 0)

    def test_timeout_raises(self):
        teacher, _, _, _ = self.build(
            arm=ShakyArm(T_TAUGHT),
            teach={"still_timeout": 0.2, "still_window": 0.05},
        )
        with self.assertRaises(RuntimeError):
            teacher.wait_still()


class GeometricMethodTest(TeachDragTestCase):
    def test_geometric_variant_paths(self):
        geo_corr = self.base / "geometric" / "smoke_grenade_correction.npy"
        teacher, _, _, _ = self.build(
            answers=["", ""],
            corrections={"烟雾弹": geo_corr},
            method="geometric",
        )
        teacher.run("烟雾弹", T_TAUGHT, "测试来源")

        record_dirs = list(self.records_root.glob("geometric_烟雾弹_*"))
        self.assertEqual(len(record_dirs), 1)
        saved = np.load(record_dirs[0] / "geometric_correction.npy")
        np.testing.assert_allclose(saved, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(np.load(geo_corr), saved, atol=1e-15)
        payload = json.loads((record_dirs[0] / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["method"], "geometric")
        self.assertFalse((record_dirs[0] / "correction.npy").is_file())

    def test_paths_for_method(self):
        grasp = {
            "icp_corrections": {"手电筒": Path("/x/icp/flashlight_correction.npy")},
            "geometric_corrections": {"手电筒": Path("/x/geo/flashlight_correction.npy")},
        }
        corr, _ = td.paths_for_method("geometric", grasp)
        self.assertEqual(corr, grasp["geometric_corrections"])
        corr, _ = td.paths_for_method("icp", grasp)
        self.assertEqual(corr, grasp["icp_corrections"])


class InputValidationTest(TeachDragTestCase):
    def test_unknown_object_rejected(self):
        teacher, arm, _, _ = self.build(answers=[""])
        with self.assertRaises(ValueError):
            teacher.run("不存在的物体", np.eye(4), "测试来源")
        self.assertEqual(arm.gripper_widths, [])

    def test_icp_run_saves_reference_pose(self):
        teacher, _, _, _ = self.build(answers=["", ""])
        teacher.run("手电筒", T_TAUGHT, "测试来源")
        np.testing.assert_allclose(
            np.load(self.corrections["手电筒"].parent / "flashlight_correction_reference.npy"),
            T_TAUGHT,
            atol=1e-15,
        )


if __name__ == "__main__":
    unittest.main()
