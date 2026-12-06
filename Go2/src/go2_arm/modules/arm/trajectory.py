"""关节空间轨迹：TRRT*（移植自 go2_env.py）+ 三次样条 + 含曲率项的限速重定时。"""
import math
import random
from typing import Callable, List, Optional

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


class _Node:
    __slots__ = ("config", "parent", "cost")

    def __init__(self, config: np.ndarray, parent: Optional["_Node"] = None, cost: float = 0.0):
        self.config = config
        self.parent = parent
        self.cost = cost


def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return np.linalg.norm(a - b)


def _collision_free(a: np.ndarray, b: np.ndarray, validator: Callable[[np.ndarray], bool]) -> bool:
    d = np.linalg.norm(b - a)
    if d < 1e-9:
        return bool(validator(a))
    steps = max(2, int(np.ceil(d / 0.02)))
    for t in np.linspace(0.0, 1.0, steps + 1):
        if not validator(a * (1.0 - t) + b * t):
            return False
    return True


def _smooth_path(path: List[np.ndarray], validator: Callable[[np.ndarray], bool],
                 rng: random.Random, iterations: int = 50) -> List[np.ndarray]:
    for _ in range(iterations):
        if len(path) < 3:
            break
        i = rng.randint(0, len(path) - 3)
        j = rng.randint(i + 2, len(path) - 1)
        if _collision_free(path[i], path[j], validator):
            path = path[:i + 1] + path[j:]
    return path


def trrt_star_optimized(
    start: np.ndarray,
    goal: np.ndarray,
    validator: Callable[[np.ndarray], bool],
    joint_limits: List,
    max_iter: int = 5000,
    step_size: float = 0.1,
    radius: float = 0.5,
    init_temp: float = 1.0,
    k0: float = 0.1,
    alpha: float = 0.95,
    beta: float = 1.1,
    rng: Optional[random.Random] = None,
) -> Optional[List[np.ndarray]]:
    rng = rng or random.Random(0)
    tree: List[_Node] = [_Node(start.copy())]
    configs = [start.copy()]
    temperature = init_temp

    for i in range(max_iter):
        k = k0 + (1 - k0) * (i / max_iter)
        if rng.random() < k:
            sample = goal.copy()
        else:
            sample = np.array([rng.uniform(l[0], l[1]) for l in joint_limits])

        kd = cKDTree(configs)
        dist, idx = kd.query(sample)
        nearest = tree[idx]

        direction = sample - nearest.config
        d = np.linalg.norm(direction)
        if d < 1e-6:
            continue
        new_cfg = nearest.config + (direction / d) * min(step_size, d)

        n_checks = max(2, int(d / step_size))
        free = True
        for j in range(1, n_checks + 1):
            inter = nearest.config + direction * (j / (n_checks + 1))
            if not validator(inter):
                free = False
                break
        if not free:
            continue

        delta = _euclidean(nearest.config, new_cfg)
        new_cost = nearest.cost + delta
        if delta > 0 and math.exp(-delta / temperature) < rng.random():
            temperature *= beta
            continue
        temperature = max(temperature * alpha, 1e-3)

        new_node = _Node(new_cfg.copy(), parent=nearest, cost=new_cost)

        idxs = kd.query_ball_point(new_cfg, r=radius)
        for j in idxs:
            n = tree[j]
            dnj = _euclidean(n.config, new_cfg)
            cost_through = n.cost + dnj
            if cost_through < new_node.cost and _collision_free(n.config, new_cfg, validator):
                new_node.parent = n
                new_node.cost = cost_through
        tree.append(new_node)
        configs.append(new_cfg.copy())

        for j in idxs:
            n = tree[j]
            dnj = _euclidean(n.config, new_cfg)
            rew_cost = new_node.cost + dnj
            if rew_cost < n.cost and _collision_free(new_cfg, n.config, validator):
                n.parent = new_node
                n.cost = rew_cost

        if _euclidean(new_cfg, goal) < step_size and _collision_free(new_cfg, goal, validator):
            goal_node = _Node(goal.copy(), parent=new_node, cost=new_node.cost + _euclidean(new_cfg, goal))
            path, cur = [], goal_node
            while cur:
                path.append(cur.config)
                cur = cur.parent
            path = path[::-1]
            return _smooth_path(path, validator, rng)

    return None


class Trajectory:
    def __init__(self, positions, times, velocities):
        self.positions = np.asarray(positions, dtype=np.float64)
        self.times = np.asarray(times, dtype=np.float64)
        self.velocities = np.asarray(velocities, dtype=np.float64)
        self.duration = float(self.times[-1])

    def sample(self, t: float):
        """t 时刻的关节位置，返回 (q, 是否已到终点)。

        用各采样点的位置和速度做三次 Hermite 插值：指令速度连续。线性插值会让
        相邻采样段之间出现速度跳变，在控制周期上看加速度被放大好几倍。
        """
        if t >= self.duration:
            return self.positions[-1], True
        k = int(np.searchsorted(self.times, t, side="right")) - 1
        span = self.times[k + 1] - self.times[k]
        if span <= 0.0:
            return self.positions[k + 1], False
        u = (t - self.times[k]) / span
        u2, u3 = u * u, u * u * u
        q = ((2.0 * u3 - 3.0 * u2 + 1.0) * self.positions[k]
             + (u3 - 2.0 * u2 + u) * span * self.velocities[k]
             + (-2.0 * u3 + 3.0 * u2) * self.positions[k + 1]
             + (u3 - u2) * span * self.velocities[k + 1])
        return q, False


def time_optimal_retime(positions, v_cap: float, a_cap: float) -> Trajectory:
    """按索引等距采样的路径点 → 时间参数轨迹，起末速度为 0。

    约束逐关节成立：|q'|·ṡ ≤ v_cap，|q''|·ṡ² + |q'|·|s̈| ≤ a_cap。
    曲率部分 |q''|ṡ² 在仿真版里被忽略了，真机上必须算进去。
    """
    x = np.asarray(positions, dtype=np.float64)
    M = x.shape[0]
    if M < 2 or not np.any(np.abs(np.diff(x, axis=0)) > 1e-12):
        return Trajectory(x, np.zeros(M), np.zeros_like(x))
    ds = 1.0 / (M - 1)
    secant = np.diff(x, axis=0) / ds                     # 每一段的位移率 (M-1, n)

    # 一阶导取相邻两段割线中的较大者：中心差分在相邻两段长短突变时会低估段内位移率
    a = np.empty_like(x)
    a[0], a[-1] = np.abs(secant[0]), np.abs(secant[-1])
    a[1:-1] = np.maximum(np.abs(secant[1:]), np.abs(secant[:-1]))
    ddq_ds = np.zeros_like(x)
    ddq_ds[1:-1] = (x[2:] - 2.0 * x[1:-1] + x[:-2]) / (ds * ds)
    b = np.abs(ddq_ds)
    a_max = a.max(axis=1)
    b_max = b.max(axis=1)
    moving = a > 1e-12

    limit = np.full(M, np.inf)
    limit[a_max > 1e-12] = v_cap / a_max[a_max > 1e-12]
    curved = b_max > 1e-12
    limit[curved] = np.minimum(limit[curved], np.sqrt(a_cap / b_max[curved]))

    def budget(k: int, v: float) -> float:
        """采样点 k 在速度 v 下，还能分给切向加速度 s̈ 的余量。"""
        if not moving[k].any():
            return math.inf
        if not math.isfinite(v):
            return 0.0
        return max(0.0, float(np.min((a_cap - b[k][moving[k]] * v * v) / a[k][moving[k]])))

    def reach(k_from: int, v_from: float, k_to: int) -> float:
        """从采样点 k_from（速度 v_from）走到相邻的 k_to 时，k_to 处允许的最大速度平方。"""
        # 起点约束：b·v² + a·|s̈| ≤ a_cap
        u2 = v_from * v_from + 2.0 * ds * budget(k_from, v_from)
        # 终点约束：b·u² + a·(u² − v²)/(2ds) ≤ a_cap
        m = moving[k_to]
        if m.any():
            a_i, b_i = a[k_to][m], b[k_to][m]
            u2 = min(u2, float(np.min((a_cap + a_i * v_from * v_from / (2.0 * ds))
                                      / (b_i + a_i / (2.0 * ds)))))
        return min(u2, limit[k_to] * limit[k_to])

    v = np.zeros(M)
    for k in range(1, M):
        v[k] = math.sqrt(reach(k - 1, v[k - 1], k))
    if not np.all(np.isfinite(v[:-1])):
        raise RuntimeError("retime: 速度剖面出现非有限值")

    # 前向、后向交替，每轮只降不升，直到不再变化；尖拐点处 reach 对起点速度不单调，
    # 只做一遍前向+后向不能保证两端的约束同时成立。
    for _ in range(100):
        changed = False
        v[M - 1] = 0.0
        for k in range(M - 2, -1, -1):
            u = math.sqrt(reach(k + 1, v[k + 1], k))
            if u < v[k]:
                v[k], changed = u, True
        for k in range(1, M):
            u = math.sqrt(reach(k - 1, v[k - 1], k))
            if u < v[k]:
                v[k], changed = u, True
        if not changed:
            break
    else:
        raise RuntimeError("retime: 前向后向迭代未收敛")

    sum_v = v[:-1] + v[1:]
    displaced = np.abs(np.diff(x, axis=0)).max(axis=1) > 1e-12
    if np.any(displaced & (sum_v <= 1e-12)):
        raise RuntimeError("retime: 速度剖面出现死区")
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = np.where(sum_v > 0.0, 2.0 * ds / sum_v, 0.0)
    times = np.concatenate(([0.0], np.cumsum(dt)))

    # 各采样点的关节速度 = 路径导数 × 路径速度，供 Hermite 插值使用
    dq_ds = np.empty_like(x)
    dq_ds[1:-1] = (x[2:] - x[:-2]) / (2.0 * ds)
    dq_ds[0] = (x[1] - x[0]) / ds
    dq_ds[-1] = (x[-1] - x[-2]) / ds
    return Trajectory(x, times, dq_ds * v[:, None])


def plan_joint_trajectory(
    start: np.ndarray,
    goal: np.ndarray,
    joint_limits,
    validator: Callable[[np.ndarray], bool],
    v_cap: float,
    a_cap: float,
    margin: float = 0.02,
    rng: Optional[random.Random] = None,
    max_iter: int = 5000,
    step_size: float = 0.05,
    radius: float = 0.2,
) -> Trajectory:
    """关节空间规划：start（实测）→ goal，输出限速限加速度的时间参数轨迹。

    validator 是留了 margin 的可行空间；start 允许落在 margin 带里（比如刚从
    示教模式切回来），此时先沿直线收到带内再开始规划。
    """
    start = np.asarray(start, dtype=np.float64).reshape(-1)
    goal = np.asarray(goal, dtype=np.float64).reshape(-1)
    limits = np.asarray(joint_limits, dtype=np.float64).reshape(-1, 2)
    lower, upper = limits[:, 0], limits[:, 1]
    if start.shape[0] != limits.shape[0] or goal.shape[0] != limits.shape[0]:
        raise ValueError("start/goal/joint_limits 维度不一致")
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(goal))):
        raise ValueError("start/goal 含非有限值")
    if np.any(start < lower) or np.any(start > upper):
        raise ValueError("start 超出关节限位: %s" % np.array2string(start, precision=3))
    if not validator(goal):
        raise ValueError("goal 不在可行空间内: %s" % np.array2string(goal, precision=3))
    inner = np.clip(start, lower + margin, upper - margin)
    if not validator(inner):
        raise ValueError("start 收缩到 margin 带内后不可行")

    if _collision_free(inner, goal, validator):
        path = [inner, goal]
    else:
        inner_limits = np.stack([lower + margin, upper - margin], axis=1).tolist()
        path = trrt_star_optimized(inner, goal, validator, inner_limits,
                                   max_iter=max_iter, step_size=step_size, radius=radius, rng=rng)
        if path is None:
            raise RuntimeError("TRRT* 未找到路径")

    waypoints = np.stack(path)
    n = len(path)
    s = np.linspace(0.0, 1.0, max(100, n * 5))
    if n == 2:
        samples = waypoints[0] + s[:, None] * (waypoints[1] - waypoints[0])
    else:
        samples = CubicSpline(np.linspace(0.0, 1.0, n), waypoints, axis=0)(s)
        if not all(validator(q) for q in samples):
            raise RuntimeError("样条曲线离开可行空间")
    samples[0], samples[-1] = waypoints[0], waypoints[-1]
    if np.any(np.abs(start - inner) > 1e-12):
        samples = np.vstack((start, samples))

    if np.any(samples < lower - 1e-9) or np.any(samples > upper + 1e-9):
        raise RuntimeError("轨迹超出关节限位")
    return time_optimal_retime(samples, v_cap, a_cap)
