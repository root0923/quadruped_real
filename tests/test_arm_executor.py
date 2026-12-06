import math
import pathlib
import sys
import unittest

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Go2/src/go2_arm"))

from modules.arm import executor as ae  # noqa: E402
from modules.arm import kinematics as ak  # noqa: E402
from modules import config as rrc  # noqa: E402

YAML_PATH = ROOT / "Go2/src/go2_arm/config/go_arm.yaml"
X5_URDF = ROOT / "ARX_X5/py/arx_x5_python/bimanual/script/x5_2025.urdf"
DT = 0.01
Q_HOME = np.array([0.3, 1.4, 1.1, -0.4, 0.5, 0.2])
Q_FAR = np.array([0.9, 1.6, 1.0, -0.8, 0.9, -1.0])
Q_OTHER = np.array([-0.6, 2.2, 1.6, 0.6, -0.7, 0.8])


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self):
        self.t += DT


class Log:
    def __init__(self):
        self.messages = []

    def loginfo(self, message):
        self.messages.append(("info", message))

    def logwarn(self, message):
        self.messages.append(("warn", message))

    def logerr(self, message):
        self.messages.append(("error", message))

    def text(self):
        return "\n".join(message for _, message in self.messages)

    def count(self, needle):
        return sum(needle in message for _, message in self.messages)


class RecorderArm(ae.RehearsalArm):
    """记下每条指令及其时刻。"""

    def __init__(self, start, lag=0):
        ae.RehearsalArm.__init__(self, start)
        self.history = [np.asarray(start, dtype=float).copy()] * (lag + 1)
        self.commands = []

    def positions(self):
        return self.history[-1].copy()

    def command(self, q):
        q = np.asarray(q, dtype=float).copy()
        self.commands.append(q)
        self.history.insert(0, q)
        self.history.pop()


def make_settings(**overrides):
    cfg = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    cfg["arm"].update(overrides)
    return rrc.arm_settings(cfg)


def build(arm=None, start=None, **overrides):
    chain = ak.Chain.from_urdf(X5_URDF, "link6", root_link="base_link")
    clock, log = FakeClock(), Log()
    arm = arm or RecorderArm(np.zeros(chain.dof) if start is None else start)
    executor = ae.ArmExecutor(arm, chain, make_settings(**overrides), log=log, clock=clock)
    return executor, arm, chain, clock, log


def run(executor, clock, limit=5000):
    """按控制周期推进，直到连续两个周期都空闲（执行中登记的目标会在下一周期才被取走）。"""
    steps = idle = 0
    while steps < limit and idle < 2:
        clock.advance()
        executor.step()
        idle = 0 if executor.busy() else idle + 1
        steps += 1
    assert idle >= 2, "executor still busy after %d steps" % limit
    return steps


def assert_reached(test, executor, arm, chain, q_true):
    T_true = chain.fk(q_true)
    T_now = executor.measured_pose()
    test.assertLessEqual(np.linalg.norm(T_now[:3, 3] - T_true[:3, 3]), 1e-3)
    test.assertLessEqual(np.linalg.norm(ak.rotation_vector(T_true[:3, :3] @ T_now[:3, :3].T)), 1e-2)


class TargetExecutionTest(unittest.TestCase):
    def test_target_is_reached(self):
        arm = RecorderArm(np.array([0.1, 1.0, 0.8, 0.0, 0.3, 0.0]))
        executor, arm, chain, clock, log = build(arm=arm)
        executor.submit_target(chain.fk(Q_HOME))
        self.assertFalse(executor.busy())
        steps = run(executor, clock)
        self.assertFalse(executor.busy())
        self.assertGreater(steps, 20)
        np.testing.assert_allclose(arm.positions(), Q_HOME, atol=5e-3)
        assert_reached(self, executor, arm, chain, Q_HOME)

    def test_ik_works_from_the_stretched_zero_pose(self):
        # 上电时臂可能停在零位（完全伸直，雅可比奇异），第一个目标也要能解
        executor, arm, chain, clock, log = build()
        executor.submit_target(chain.fk(Q_HOME))
        run(executor, clock)
        self.assertFalse(executor.busy())
        assert_reached(self, executor, arm, chain, Q_HOME)

    def test_stream_respects_speed_and_acceleration_caps(self):
        executor, arm, chain, clock, log = build(start=Q_HOME)
        executor.submit_target(chain.fk(Q_FAR))
        run(executor, clock)
        assert_reached(self, executor, arm, chain, Q_FAR)
        times = DT * np.arange(len(arm.commands))
        vel = np.diff(arm.commands, axis=0) / DT
        acc = np.diff(vel, axis=0) / DT
        self.assertLessEqual(np.abs(vel).max(), 2.5 * (1 + 1e-6), "velocity cap exceeded")
        self.assertLessEqual(np.abs(acc).max(), 8.0 * (1 + 1e-6), "acceleration cap exceeded")

    def test_resent_target_is_ignored(self):
        executor, arm, chain, clock, log = build()
        target = chain.fk(Q_HOME)
        executor.submit_target(target)
        run(executor, clock)
        sent = len(arm.commands)
        for _ in range(3):            # 上层等到位期间按 2Hz 重发
            executor.submit_target(target)
            run(executor, clock)
        self.assertEqual(len(arm.commands), sent)

    def test_latest_target_wins_while_busy(self):
        executor, arm, chain, clock, log = build()
        executor.submit_target(chain.fk(Q_HOME))
        clock.advance()
        executor.step()
        self.assertTrue(executor.busy())
        executor.submit_target(chain.fk(Q_FAR))
        executor.submit_target(chain.fk(Q_OTHER))
        run(executor, clock)
        self.assertFalse(executor.busy())
        assert_reached(self, executor, arm, chain, Q_OTHER)
        self.assertEqual(log.count("轨迹规划完成"), 2)

    def test_rejected_targets_never_move_the_arm(self):
        executor, arm, chain, clock, log = build(start=Q_HOME)
        before = arm.positions()

        outside = chain.fk(Q_HOME).copy()
        outside[:3, 3] += [2.0, 0.0, 0.0]
        executor.submit_target(outside)
        run(executor, clock)
        self.assertIn("超出工作空间", log.text())

        too_far = ak.make_transform(np.eye(3), [0.65, 0.5, 0.0])   # 盒子内，但超出臂展
        executor.submit_target(too_far)
        run(executor, clock)
        self.assertIn("规划失败", log.text())

        p = chain.fk(Q_FAR)[:3, 3]
        executor, arm, chain, clock, log = build(
            start=Q_HOME, keep_out_boxes=[[p[0] - 0.05, p[1] - 0.05, p[2] - 0.05,
                                           p[0] + 0.05, p[1] + 0.05, p[2] + 0.05]])
        executor.submit_target(chain.fk(Q_FAR))
        run(executor, clock)
        self.assertIn("规划失败", log.text())

        np.testing.assert_array_equal(arm.positions(), Q_HOME)
        self.assertFalse(executor.busy())

    def test_lagging_arm_holds_goal_until_it_settles(self):
        # 臂滞后 0.3s 跟不上指令：轨迹走完后要继续下发终点等它，而不是立刻收工
        arm = RecorderArm(Q_HOME.copy(), lag=30)
        executor, arm, chain, clock, log = build(arm=arm)
        executor.submit_target(chain.fk(Q_FAR))
        run(executor, clock)
        np.testing.assert_allclose(arm.commands[-1], Q_FAR, atol=5e-3)
        self.assertLessEqual(np.max(np.abs(arm.positions() - Q_FAR)), 0.02 + 1e-9)
        self.assertNotIn("没在", log.text())

        arm = RecorderArm(Q_HOME.copy(), lag=30)
        executor, arm, chain, clock, log = build(arm=arm, settle_timeout=0.02)
        executor.submit_target(chain.fk(Q_FAR))
        run(executor, clock)
        self.assertFalse(executor.busy())
        self.assertIn("没在", log.text())


class GripperMappingTest(unittest.TestCase):
    def test_width_maps_linearly_onto_official_range(self):
        # 出厂配置是官方 2023 版的 0~5 刻度：0.06m→5.0，0.03m→3.2，0→1.4
        executor, arm, chain, clock, log = build()
        for width in (0.06, 0.03, 0.0, 0.001, 0.2):
            executor.set_gripper_width(width)
        np.testing.assert_allclose(arm.gripper_commands, [5.0, 3.2, 1.4, 1.46, 5.0], atol=1e-5)

    def test_explicit_gripper_range(self):
        executor, arm, chain, clock, log = build(gripper_open_cmd=5.0, gripper_close_cmd=0.0)
        for width in (0.06, 0.0):
            executor.set_gripper_width(width)
        np.testing.assert_allclose(arm.gripper_commands, [5.0, 0.0])


if __name__ == "__main__":
    unittest.main()
