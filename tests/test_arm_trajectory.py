import pathlib
import random
import sys
import unittest

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Go2/src/go2_arm"))

from modules.arm import trajectory as at  # noqa: E402

LIMITS = np.array([[-2.35, 2.35], [-1.57, 1.57], [-1.57, 1.57],
                   [-2.35, 2.35], [-1.57, 1.57], [-2.35, 2.35]])
V_CAP, A_CAP = 2.5, 8.0


def limits_validator(limits, margin=0.0):
    lo = np.asarray(limits)[:, 0] + margin
    hi = np.asarray(limits)[:, 1] - margin

    def valid(q):
        q = np.asarray(q, dtype=np.float64)
        return bool(np.all(np.isfinite(q)) and np.all(q >= lo) and np.all(q <= hi))

    return valid


def finite_differences(traj):
    """按时间戳线性插值执行时的分段速度，以及相邻两段的平均加速度。"""
    dt = np.diff(traj.times)
    keep = dt > 0
    vel = np.diff(traj.positions, axis=0)[keep] / dt[keep][:, None]
    t_mid = 0.5 * (traj.times[:-1] + traj.times[1:])[keep]
    acc = np.diff(vel, axis=0) / np.diff(t_mid)[:, None]
    return vel, acc


def plan(start, goal, limits=LIMITS, margin=0.02, validator=None, rng=None):
    return at.plan_joint_trajectory(np.array(start, dtype=float), np.array(goal, dtype=float), limits,
                                    validator or limits_validator(limits, margin),
                                    V_CAP, A_CAP, margin=margin, rng=rng)


def assert_within_caps(test, traj):
    vel, acc = finite_differences(traj)
    test.assertLessEqual(np.abs(vel).max(), V_CAP * (1 + 1e-9), "velocity cap exceeded")
    test.assertLessEqual(np.abs(acc).max(), A_CAP * (1 + 1e-9), "acceleration cap exceeded")


class RetimeTest(unittest.TestCase):
    def test_single_joint_trapezoid_duration(self):
        traj = plan(np.zeros(6), [1.0, 0, 0, 0, 0, 0])
        # d/v + v/a = 0.4 + 0.3125
        self.assertAlmostEqual(traj.duration, 0.7125, delta=0.7125 * 0.015)
        assert_within_caps(self, traj)

    def test_short_move_is_triangular(self):
        traj = plan(np.zeros(6), [0.3, 0, 0, 0, 0, 0])
        # 2·sqrt(d/a) = 0.3873
        self.assertAlmostEqual(traj.duration, 2 * np.sqrt(0.3 / A_CAP), delta=0.3873 * 0.015)

    def test_stationary_target(self):
        traj = plan(np.zeros(6), np.zeros(6))
        self.assertEqual(traj.duration, 0.0)
        q, done = traj.sample(0.0)
        self.assertTrue(done)
        np.testing.assert_array_equal(q, np.zeros(6))

    def test_sample_endpoints(self):
        goal = [0.5, 0.2, -0.3, 0, 0.1, 0]
        traj = plan(np.zeros(6), goal)
        self.assertTrue(np.all(np.diff(traj.times) >= 0))
        q, done = traj.sample(0.0)
        self.assertFalse(done)
        np.testing.assert_allclose(q, np.zeros(6), atol=1e-12)
        q, done = traj.sample(traj.duration / 2)
        self.assertFalse(done)
        q, done = traj.sample(traj.duration + 1.0)
        self.assertTrue(done)
        np.testing.assert_allclose(q, goal, atol=1e-12)

    def test_straight_joint_path_when_clear(self):
        start = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.4])
        goal = np.array([0.9, 0.4, -0.5, 0.3, -0.2, 0.6])
        traj = plan(start, goal)
        unit = (goal - start) / np.linalg.norm(goal - start)
        rel = traj.positions - start
        along = rel @ unit
        np.testing.assert_allclose(rel - along[:, None] * unit, 0.0, atol=1e-9)
        self.assertTrue(np.all(np.diff(along) >= -1e-12))

    def test_caps_hold_on_straight_moves(self):
        rng = np.random.RandomState(7)
        for _ in range(40):
            lo, hi = LIMITS[:, 0] + 0.1, LIMITS[:, 1] - 0.1
            start = lo + rng.uniform(0.0, 1.0, 6) * (hi - lo)
            goal = lo + rng.uniform(0.0, 1.0, 6) * (hi - lo)
            assert_within_caps(self, plan(start, goal))

    def test_caps_hold_on_curved_splines(self):
        rng = np.random.RandomState(11)
        for _ in range(20):
            waypoints = rng.uniform(-1.2, 1.2, (rng.randint(3, 7), 6))
            samples = CubicSpline(np.linspace(0.0, 1.0, len(waypoints)), waypoints, axis=0)(
                np.linspace(0.0, 1.0, 300))
            traj = at.time_optimal_retime(samples, V_CAP, A_CAP)
            assert_within_caps(self, traj)

    def test_caps_hold_on_random_splines_with_varied_caps(self):
        rng = np.random.RandomState(2026)
        for _ in range(60):
            v_cap, a_cap = rng.uniform(0.5, 4.0), rng.uniform(2.0, 20.0)
            waypoints = rng.uniform(-2.0, 2.0, (rng.randint(2, 9), 6))
            samples = CubicSpline(np.linspace(0.0, 1.0, len(waypoints)), waypoints, axis=0)(
                np.linspace(0.0, 1.0, int(rng.choice([100, 200, 500]))))
            vel, acc = finite_differences(at.time_optimal_retime(samples, v_cap, a_cap))
            self.assertLessEqual(np.abs(vel).max(), v_cap * (1 + 1e-9), "velocity cap exceeded")
            self.assertLessEqual(np.abs(acc).max(), a_cap * (1 + 1e-9), "acceleration cap exceeded")

    def test_sampled_command_stream_respects_caps(self):
        # 桥接节点按固定周期取点下发，取出来的指令流本身也要满足上限
        goal = [0.6, -0.6, 0.1, -0.4, 0.4, -1.2]
        traj = plan(np.zeros(6), goal)
        for period in (0.001, 0.01, 0.037):
            ts = np.arange(0.0, traj.duration, period)
            qs = np.array([traj.sample(float(t))[0] for t in ts] + [np.asarray(goal, dtype=float)])
            vel = np.diff(qs, axis=0) / period
            acc = np.diff(vel, axis=0) / period
            self.assertLessEqual(np.abs(vel).max(), V_CAP * (1 + 1e-6), "velocity cap exceeded")
            self.assertLessEqual(np.abs(acc).max(), A_CAP * (1 + 1e-6), "acceleration cap exceeded")

    def test_curvature_slows_the_path_down(self):
        waypoints = np.zeros((3, 6))
        waypoints[1, 0] = waypoints[2, 0] = 1.0
        waypoints[2, 1] = 1.0                                  # 在中点直角拐弯
        samples = CubicSpline(np.linspace(0.0, 1.0, 3), waypoints, axis=0)(np.linspace(0.0, 1.0, 300))
        curved = at.time_optimal_retime(samples, V_CAP, A_CAP).duration
        ignored = at.time_optimal_retime(samples, V_CAP, 1e9).duration   # 去掉加速度约束
        self.assertGreater(curved, ignored * 1.05)


class PlanTest(unittest.TestCase):
    def test_start_in_margin_band_is_pulled_in_first(self):
        limits = np.array([[-1.57, 1.57], [-0.1, 3.6], [-0.1, 3.0],
                           [-1.29, 1.29], [-1.48, 1.48], [-1.74, 1.74]])
        start = [0.0, -0.1, 1.0, 0.0, 0.0, 0.0]      # joint2 正压在硬限位上
        goal = [0.3, 1.0, 1.2, 0.2, -0.3, 0.1]
        traj = plan(start, goal, limits=limits, margin=0.02)
        np.testing.assert_allclose(traj.positions[0], start)
        self.assertGreaterEqual(traj.positions[1:, 1].min(), -0.08 - 1e-9)
        self.assertTrue(np.all(traj.positions >= limits[:, 0] - 1e-12))
        self.assertTrue(np.all(traj.positions <= limits[:, 1] + 1e-12))
        np.testing.assert_allclose(traj.positions[-1], goal)
        assert_within_caps(self, traj)

    def test_rejects_bad_endpoints(self):
        with self.assertRaises(ValueError):        # goal 落在 margin 带内
            plan(np.zeros(6), [2.34, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):        # start 超出硬限位
            plan([2.4, 0, 0, 0, 0, 0], np.zeros(6))
        with self.assertRaises(ValueError):
            plan([np.nan, 0, 0, 0, 0, 0], np.zeros(6))

    def test_keep_out_box_forces_a_detour(self):
        limits = np.array([[-1.57, 1.57]] * 6)
        base = limits_validator(limits)

        def validator(q):
            return base(q) and not (abs(q[0] - 0.5) < 0.2 and abs(q[1]) < 0.3)

        start, goal = np.zeros(6), np.array([1.0, 0, 0, 0, 0, 0])
        self.assertFalse(validator([0.5, 0, 0, 0, 0, 0]))       # 直线路径被禁区挡住
        traj = plan(start, goal, limits=limits, margin=0.0, validator=validator, rng=random.Random(3))
        self.assertTrue(all(validator(q) for q in traj.positions))
        np.testing.assert_allclose(traj.positions[-1], goal)
        self.assertGreater(np.abs(traj.positions[:, 1]).max(), 0.29)   # 确实绕了出去
        assert_within_caps(self, traj)


if __name__ == "__main__":
    unittest.main()
