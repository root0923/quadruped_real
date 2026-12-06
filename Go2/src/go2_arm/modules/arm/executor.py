"""机械臂执行器（待命，未接入主链路）：把方舟坐标系下的末端目标变成 X5 关节轨迹并下发。

方舟接口没有速度输入通道；真臂实测自带运动速度不合规时，才用本模块按 v_cap/a_cap 限速。
不依赖 ROS。
"""
import threading
import time

import numpy as np

from modules.arm import kinematics as ak
from modules.arm import trajectory as at


class _ConsoleLog:
    @staticmethod
    def loginfo(message):
        print("[INFO] " + message, flush=True)

    @staticmethod
    def logwarn(message):
        print("[WARN] " + message, flush=True)

    @staticmethod
    def logerr(message):
        print("[ERROR] " + message, flush=True)


class RehearsalArm:
    """空跑：指令原样当作反馈，不连硬件。"""

    def __init__(self, start):
        self._q = np.asarray(start, dtype=np.float64).copy()
        self.gripper_commands = []
        self.mode = "position"

    def positions(self):
        return self._q.copy()

    def command(self, q):
        self._q = np.asarray(q, dtype=np.float64).copy()
        self.mode = "position"

    def gripper(self, cmd):
        self.gripper_commands.append(float(cmd))

    def enter_gravity_comp(self):
        self.mode = "gravity_comp"

    def enter_position_hold(self):
        self.mode = "position"


class ArmExecutor:
    """单线程执行：step() 由控制线程按固定周期调用，其他线程只做登记。"""

    def __init__(self, arm, chain, settings, log=_ConsoleLog, clock=time.monotonic):
        self._arm = arm
        self._chain = chain
        self._s = settings
        self._log = log
        self._now = clock
        self._pending = None
        self._lock = threading.Lock()
        self._traj = None
        self._goal_q = None
        self._t0 = 0.0
        self._last_goal = None
        margin = settings["limit_margin"]
        self._inner_limits = np.stack([settings["joint_limits"][:, 0] + margin,
                                       settings["joint_limits"][:, 1] - margin], axis=1)
        self._inside_keep_out = self._make_keep_out_test()

    def _make_keep_out_test(self):
        """返回 q → 是否有任一关节原点或末端落进禁区。"""
        boxes = [np.asarray(box, dtype=np.float64) for box in self._s["keep_out_boxes"]]

        def inside(q):
            if not boxes:
                return False
            T, points, _ = self._chain.frames(q)
            points = np.vstack((points, T[:3, 3]))
            return any(np.any(np.all(points > box[:3], axis=1) & np.all(points < box[3:], axis=1))
                       for box in boxes)

        return inside

    def _validator(self, q):
        q = np.asarray(q, dtype=np.float64)
        return (q.shape[0] == self._chain.dof and bool(np.all(np.isfinite(q)))
                and bool(np.all(q >= self._inner_limits[:, 0]))
                and bool(np.all(q <= self._inner_limits[:, 1]))
                and not self._inside_keep_out(q))

    def busy(self):
        return self._traj is not None

    def submit_target(self, T_target):
        """登记末端目标（方舟坐标系）；执行中只保留最新的一个。"""
        with self._lock:
            self._pending = np.asarray(T_target, dtype=np.float64).copy()

    def measured_pose(self):
        """当前法兰位姿，方舟坐标系下的 URDF 正解。"""
        return self._chain.fk(self._arm.positions())

    def set_gripper_width(self, width):
        """开口宽度（m）线性映射成 SDK 夹爪指令。"""
        ratio = min(max(float(width) / self._s["gripper_max_width"], 0.0), 1.0)
        lo, hi = self._s["gripper_close_cmd"], self._s["gripper_open_cmd"]
        self._arm.gripper(lo + (hi - lo) * ratio)

    def step(self):
        """控制周期里调用一次：空闲时取目标并规划，执行中按墙钟时间下发轨迹点。"""
        if self._traj is None:
            with self._lock:
                target, self._pending = self._pending, None
            if target is not None:
                self._begin(target)
            if self._traj is None:
                return
        now = self._now()
        q, finished = self._traj.sample(now - self._t0)
        # 轨迹走完后继续下发终点，等实测跟上来（带载时臂会滞后）
        self._arm.command(self._goal_q if finished else q)
        if finished:
            error = float(np.max(np.abs(self._arm.positions() - self._goal_q)))
            if error <= self._s["settle_tol"]:
                self._traj = None
            elif now >= self._t0 + self._traj.duration + self._s["settle_timeout"]:
                self._log.logwarn("轨迹走完后没在 %.1fs 内到位，最大关节偏差 %.3f rad，保持目标"
                                  % (self._s["settle_timeout"], error))
                self._traj = None

    def _begin(self, T_target):
        position = T_target[:3, 3]
        if (self._last_goal is not None
                and np.linalg.norm(position - self._last_goal) < self._s["dedupe_tol"]):
            # 到位收敛期间上层按 2Hz 重发同一目标，重开一条轨迹只会拖后到位
            self._log.loginfo("目标与上一条轨迹终点一致（重发），忽略")
            return
        try:
            q_start = self._arm.positions()
            p_arm = T_target[:3, 3]
            if (np.any(p_arm < self._s["workspace_min"])
                    or np.any(p_arm > self._s["workspace_max"])):
                raise ValueError("目标超出工作空间范围（臂基座系）: %s"
                                 % np.array2string(p_arm, precision=3))
            T_link6 = T_target
            q_goal = self._chain.ik(T_link6, q_start, self._inner_limits)
            traj = at.plan_joint_trajectory(q_start, q_goal, self._s["joint_limits"], self._validator,
                                            self._s["v_cap"], self._s["a_cap"],
                                            margin=self._s["limit_margin"])
        except (ak.IKError, ValueError, RuntimeError) as exc:
            self._log.logerr("机械臂轨迹规划失败: %s" % exc)
            return
        self._log.loginfo("轨迹规划完成：%d 点 %.2fs，关节 %s → %s"
                          % (len(traj.times), traj.duration, np.array2string(q_start, precision=2),
                             np.array2string(q_goal, precision=2)))
        self._last_goal = position.copy()
        self._goal_q, self._traj, self._t0 = q_goal, traj, self._now()
