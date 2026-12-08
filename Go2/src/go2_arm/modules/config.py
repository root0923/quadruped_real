"""go2_arm 配置层：config/go_arm.yaml 是硬件、标定、抓取/几何参数的唯一来源。

使用方式：
    from modules import config as cfg
    data = cfg.load()                      # 原始 yaml
    settings = cfg.arm_settings(data)      # 机械臂硬件段（校验后）
    home = cfg.home_pose(data)             # [x, y, z, roll, pitch, yaw]，方舟坐标系
    stow = cfg.stow_pose(data)             # 抓完后的回位姿态；没配返回 None
    T = cfg.flange_cam_transform(data)     # 标定：手眼矩阵（相机 → 法兰）
    teach = cfg.teach_settings(data)       # 拖动示教的静止检测参数
    gs = cfg.grasp_settings(data)          # 抓取段（含解析好的绝对路径）
    geo = cfg.geometric_settings(data)     # 几何法算法常量
    query, obj = cfg.get_query_for_object("抓取手雷")

标定占位（[]）没填时抛 ConfigError，节点启动即失败，不会带着仿真值运行。
"""
import math
import os
from pathlib import Path

import numpy as np
import yaml

GO_ARM_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PATH = GO_ARM_DIR / "config" / "go_arm.yaml"
DATA_DIR = GO_ARM_DIR.parents[1] / "data" / "go_arm"
TEMPLATES_DIR = GO_ARM_DIR / "config" / "templates"
ICP_CORRECTIONS_DIR = GO_ARM_DIR / "config" / "corrections" / "icp"
GEOMETRIC_CORRECTIONS_DIR = GO_ARM_DIR / "config" / "corrections" / "geometric"
DEBUG_DIR = DATA_DIR / "debug"
TEACH_RECORDS_DIR = DATA_DIR / "teach_records"
LOG_DIR = DATA_DIR / "log"
# 官方 X5 仓库（只读，取 URDF 和 ROS2 控制器；与本包隔着 Go2/src 两级，即仓库根下的 ARX_X5/）
ARX_SCRIPT_DIR = GO_ARM_DIR.parents[2] / "ARX_X5" / "py" / "arx_x5_python" / "bimanual" / "script"
ARM_JOINTS = 6
ARM_URDFS = {0: "x5.urdf", 2: "x5_2025.urdf"}


class ConfigError(RuntimeError):
    """配置缺失、没填标定值，或类型/取值不对。"""


def load(path=None):
    path = Path(path or os.environ.get("GO_ARM_YAML") or DEFAULT_PATH)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError("读不到 go_arm 配置文件 %s: %s" % (path, exc))
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError("go_arm 配置不是合法 YAML（%s）: %s" % (path, exc))
    if not isinstance(data, dict):
        raise ConfigError("go_arm 配置顶层应为映射（%s）" % path)
    return data


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _missing(label):
    return ConfigError("%s 还没有填：请把标定结果写进 config/go_arm.yaml" % label)


def as_transform(value, label):
    """4×4 齐次变换矩阵；空占位或非正交旋转都报错。"""
    if value is None or (isinstance(value, (list, tuple, dict)) and len(value) == 0):
        raise _missing(label)
    try:
        T = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ConfigError("%s 不是数值矩阵" % label)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ConfigError("%s 应为 4×4 的有限数值矩阵" % label)
    R = T[:3, :3]
    if (not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9)
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)):
        raise ConfigError("%s 不是刚体变换：旋转部分须正交、行列式为 +1，末行为 0 0 0 1" % label)
    return T


def as_xyzrpy(value, label):
    """方舟位姿格式 [x, y, z, roll, pitch, yaw]（米、弧度）；俯仰角不能到 ±90°（万向锁）。"""
    if value is None or (isinstance(value, (list, tuple)) and len(value) == 0):
        raise _missing(label)
    try:
        pose = [float(v) for v in value]
    except (TypeError, ValueError):
        raise ConfigError("%s 应为 6 个数字 [x, y, z, roll, pitch, yaw]" % label)
    if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
        raise ConfigError("%s 应为 6 个有限数字 [x, y, z, roll, pitch, yaw]" % label)
    if abs(pose[4]) >= math.radians(89.0):
        raise ConfigError("%s 的 pitch 接近 ±90°，rpy 表示会退化，换一个等价写法" % label)
    return pose


def _section(cfg, name):
    section = cfg.get(name)
    if not isinstance(section, dict):
        raise ConfigError("go_arm 配置缺少 %s 段" % name)
    return section


def _typed(section, prefix, key, check, expect):
    label = "%s.%s" % (prefix, key)
    if key not in section:
        raise ConfigError("go_arm 配置缺少 %s" % label)
    value = section[key]
    if not check(value):
        raise ConfigError("%s 应为%s，当前是 %r" % (label, expect, value))
    return value


def _number(section, prefix, key, minimum=None, exclusive=False):
    def check(v):
        if not _is_number(v):
            return False
        return minimum is None or (v > minimum if exclusive else v >= minimum)

    expect = "数字" if minimum is None else ("> %s 的数字" % minimum if exclusive else "≥ %s 的数字" % minimum)
    return float(_typed(section, prefix, key, check, expect))


def _integer(section, prefix, key, minimum=None, exclusive=False):
    def check(v):
        if not _is_number(v) or v != int(v):
            return False
        return minimum is None or (v > minimum if exclusive else v >= minimum)

    expect = "整数" if minimum is None else ("> %s 的整数" % minimum if exclusive else "≥ %s 的整数" % minimum)
    return int(_typed(section, prefix, key, check, expect))


def _vector(section, prefix, key, n):
    def check(v):
        return isinstance(v, (list, tuple)) and len(v) == n and all(_is_number(e) for e in v)

    return [float(v) for v in _typed(section, prefix, key, check, "%d 个数字的列表" % n)]


def flange_cam_transform(cfg):
    """手眼矩阵：腕部相机在法兰（X5 link6，/end_effector/* 话题坐标系）下的位姿，4×4。"""
    return as_transform(_section(cfg, "hand_eye").get("t_flange_cam"), "hand_eye.t_flange_cam")


def home_pose(cfg):
    """Home 位姿，方舟坐标系的 [x, y, z, roll, pitch, yaw]。"""
    return as_xyzrpy(_section(cfg, "pick_and_place_node").get("home_pose"), "pick_and_place_node.home_pose")


def stow_pose(cfg):
    """抓完后的回位姿态（夹着物资收臂）；没配或留空返回 None，表示抓完仍回 Home。"""
    value = _section(cfg, "pick_and_place_node").get("stow_pose")
    if value is None or (isinstance(value, (list, tuple)) and len(value) == 0):
        return None
    return as_xyzrpy(value, "pick_and_place_node.stow_pose")


def teach_settings(cfg):
    """teach 段：拖动示教的静止检测参数。"""
    s = _section(cfg, "teach")
    out = {}
    for key in ("still_window", "still_pos_tol", "still_rot_tol", "still_timeout"):
        out[key] = _number(s, "teach", key, minimum=0.0, exclusive=True)
    return out


def arm_settings(cfg):
    """arm 段，逐项校验类型和取值范围。"""
    s = _section(cfg, "arm")
    p = "arm"
    out = {}

    out["can_port"] = _typed(s, p, "can_port", lambda v: isinstance(v, str) and v.strip() != "",
                             "非空字符串")
    out["arm_type"] = _typed(s, p, "arm_type", lambda v: not isinstance(v, bool) and v in ARM_URDFS,
                             "0（X5-2023）或 2（X5-2025）")
    out["urdf_path"] = ARX_SCRIPT_DIR / ARM_URDFS[out["arm_type"]]
    out["gripper_max_width"] = _number(s, p, "gripper_max_width", minimum=0.0, exclusive=True)
    out["gripper_open_cmd"] = _number(s, p, "gripper_open_cmd")
    out["gripper_close_cmd"] = _number(s, p, "gripper_close_cmd")

    for key in ("control_rate", "v_cap", "a_cap"):
        out[key] = _number(s, p, key, minimum=0.0, exclusive=True)
    margin = _number(s, p, "limit_margin", minimum=0.0)

    raw_limits = _typed(s, p, "joint_limits",
                        lambda v: isinstance(v, (list, tuple)) and len(v) == ARM_JOINTS
                        and all(isinstance(pair, (list, tuple)) and len(pair) == 2
                                and all(_is_number(e) for e in pair) and pair[0] < pair[1]
                                for pair in v),
                        "%d 组 [下限, 上限]" % ARM_JOINTS)
    out["joint_limits"] = np.asarray(raw_limits, dtype=np.float64)
    if margin * 2.0 >= float(np.min(out["joint_limits"][:, 1] - out["joint_limits"][:, 0])):
        raise ConfigError("%s.limit_margin 太大，收缩后没有可用范围" % p)
    out["limit_margin"] = margin

    out["workspace_min"] = np.asarray(_vector(s, p, "workspace_min", 3))
    out["workspace_max"] = np.asarray(_vector(s, p, "workspace_max", 3))
    if np.any(out["workspace_max"] <= out["workspace_min"]):
        raise ConfigError("%s.workspace_max 每一维都应大于 workspace_min" % p)

    def is_box(v):
        return (isinstance(v, (list, tuple)) and len(v) == 6 and all(_is_number(e) for e in v)
                and all(v[i] < v[i + 3] for i in range(3)))

    if "keep_out_boxes" not in s:
        raise ConfigError("go_arm 配置缺少 %s.keep_out_boxes" % p)
    boxes = s["keep_out_boxes"]
    if not isinstance(boxes, (list, tuple)) or not all(is_box(box) for box in boxes):
        raise ConfigError("%s.keep_out_boxes 应为 [xmin, ymin, zmin, xmax, ymax, zmax] 的列表" % p)
    out["keep_out_boxes"] = [np.asarray(box, dtype=np.float64) for box in boxes]

    out["dedupe_tol"] = _number(s, p, "dedupe_tol", minimum=0.0)
    out["settle_tol"] = _number(s, p, "settle_tol", minimum=0.0)
    out["settle_timeout"] = _number(s, p, "settle_timeout", minimum=0.0, exclusive=True)
    return out


def _name_map(section, prefix, key, allow_empty=False):
    def check(v):
        return isinstance(v, dict) and (bool(v) or allow_empty) and all(isinstance(k, str) for k in v) \
            and all(isinstance(e, str) for e in v.values())

    expect = "字符串→字符串 映射" if allow_empty else "非空的 字符串→字符串 映射"
    return dict(_typed(section, prefix, key, check, expect))


def grasp_settings(cfg):
    """grasp + objects 段：抓取流程参数与解析好的绝对路径。"""
    g = _section(cfg, "grasp")
    o = _section(cfg, "objects")
    out = {}

    out["icp_voxel_size"] = _number(g, "grasp", "icp_voxel_size", minimum=0.0, exclusive=True)
    out["voxel_leaf_size"] = _number(g, "grasp", "voxel_leaf_size", minimum=0.0, exclusive=True)
    out["symmetry_tol"] = _number(g, "grasp", "symmetry_tol", minimum=0.0)
    out["debug_save_images"] = _typed(g, "grasp", "debug_save_images",
                                      lambda v: isinstance(v, bool), "true 或 false")

    def is_z_offset(v):
        return isinstance(v, dict) and all(isinstance(k, str) and _is_number(e) for k, e in v.items())

    out["z_offset"] = {k: float(v) for k, v in
                       _typed(g, "grasp", "z_offset", is_z_offset, "物体名→数字 的映射").items()}
    out["gripper_open_width"] = _number(g, "grasp", "gripper_open_width", minimum=0.0, exclusive=True)
    out["gripper_close_width"] = _number(g, "grasp", "gripper_close_width", minimum=0.0)

    out["object_queries"] = _name_map(o, "objects", "queries")
    out["object_aliases"] = dict(_name_map(o, "objects", "aliases"))
    out["default_query"] = _typed(o, "objects", "default_query",
                                  lambda v: isinstance(v, str) and v.strip() != "", "非空字符串")
    out["templates"] = {k: TEMPLATES_DIR / v
                        for k, v in _name_map(o, "objects", "templates").items()}
    out["icp_corrections"] = {k: ICP_CORRECTIONS_DIR / v
                              for k, v in _name_map(o, "objects", "icp_corrections", allow_empty=True).items()}

    geo = _section(cfg, "geometric")
    out["geometric_objects"] = set(_typed(geo, "geometric", "objects",
                                          lambda v: isinstance(v, list) and v
                                          and all(isinstance(e, str) for e in v),
                                          "非空字符串列表"))
    out["geometric_corrections"] = {k: GEOMETRIC_CORRECTIONS_DIR / v
                                    for k, v in _name_map(geo, "geometric", "corrections").items()}
    return out


_GEOMETRIC_NUMBERS = [
    ("template_obj_dist", True), ("template_table_dist", True),
    ("contact_remove_dist", True), ("end_dev_ambig_mm", True),
    ("axis_normal_degeneracy_cos", False),
]

# 计数型参数必须是整数：numpy 新版不再接受 float 当 bin 数/窗口长度
_GEOMETRIC_INTEGERS = [
    ("min_table_points", False), ("min_object_points", False), ("profile_bins", False),
    ("profile_smooth_window", False), ("min_profile_samples", False), ("head_end_bins", False),
]


def geometric_settings(cfg):
    """geometric 段：axis_grasp 的算法常量。"""
    s = _section(cfg, "geometric")
    out = {}
    for key, positive in _GEOMETRIC_NUMBERS:
        out[key] = _number(s, "geometric", key,
                           minimum=0.0 if positive else None,
                           exclusive=positive)
    for key, positive in _GEOMETRIC_INTEGERS:
        out[key] = _integer(s, "geometric", key,
                            minimum=0.0 if positive else None,
                            exclusive=positive)
    out["body_bin_frac"] = _vector(s, "geometric", "body_bin_frac", 2)

    def is_rotation3(v):
        return (isinstance(v, (list, tuple)) and len(v) == 3
                and all(isinstance(row, (list, tuple)) and len(row) == 3
                        and all(_is_number(e) for e in row) for row in v))

    out["r_obj_tcp"] = np.asarray(_typed(s, "geometric", "r_obj_tcp", is_rotation3,
                                         "3×3 数字矩阵"), dtype=np.float64)
    det = float(np.linalg.det(out["r_obj_tcp"]))
    if not np.allclose(out["r_obj_tcp"] @ out["r_obj_tcp"].T, np.eye(3), atol=1e-9) \
            or not np.isclose(det, 1.0, atol=1e-9):
        raise ConfigError("geometric.r_obj_tcp 应为正交且行列式为 +1 的 3×3 旋转矩阵")
    out["tcp_offset_obj"] = np.asarray(_vector(s, "geometric", "tcp_offset_obj", 3), dtype=np.float64)
    return out


def get_query_for_object(user_cmd):
    """从用户命令提取物体名并返回对应九格 prompt：((query, 物体名))。"""
    data = grasp_settings(load())
    for alias, canonical in data["object_aliases"].items():
        user_cmd = user_cmd.replace(alias, canonical)
    for obj_name, query in data["object_queries"].items():
        if obj_name in user_cmd:
            return query, obj_name
    return data["default_query"], "未知物体"
