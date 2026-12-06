"""拖动示教的核心逻辑：静止检测、修正矩阵计算与存盘（不依赖 ROS）。

由示教节点调用。节点负责：回 Home、拍照检测得到预测位姿 T_predict、切换重力补偿模式；
本模块负责：确认拖动到位后的静止检测与采样、correction 计算、落盘。

修正语义与 manip_ws、仿真 teach 一致：
    T_correction = inv(T_predict) @ T_taught
运行时 target = T_predict_runtime @ T_correction。
所有位姿都在方舟控制器自报的坐标系下，臂反馈什么坐标系就用什么坐标系。
"""
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from modules import config as cfg_mod


def _log(message):
    print("[drag_teach] " + str(message), flush=True)


def _record_names(method):
    """记录目录前缀和 correction 文件名。"""
    if method == "geometric":
        return "geometric_", "geometric_correction.npy"
    return "", "correction.npy"


def paths_for_method(method, grasp):
    """icp/geometric 两种方案的修正文件映射与记录目录。"""
    if method == "geometric":
        return grasp["geometric_corrections"], cfg_mod.TEACH_RECORDS_DIR
    return grasp["icp_corrections"], cfg_mod.TEACH_RECORDS_DIR


class DragTeach:
    """一次拖动示教。arm 需提供 pose()（4×4）和 set_gripper_width(米)；其余依赖可注入以便测试。"""

    def __init__(self, arm, corrections, records_root, gripper, teach,
                 log=_log, clock=time.monotonic, sleep=time.sleep, input_fn=input, method="icp"):
        self._arm = arm
        self._corrections = dict(corrections)
        self._records_root = Path(records_root)
        self._gripper = gripper
        self._teach = teach
        self._method = method
        self._record_prefix, self._correction_filename = _record_names(method)
        self._log = log
        self._clock = clock
        self._sleep = sleep
        self._input = input_fn

    def wait_still(self):
        """等臂静止：一个完整窗口内位置波动 ≤ still_pos_tol、旋转波动 ≤ still_rot_tol。

        返回窗口平均位姿（位置取平均，姿态取最新一帧）。
        """
        window = self._teach["still_window"]
        pos_tol = self._teach["still_pos_tol"]
        rot_tol = self._teach["still_rot_tol"]
        timeout = self._teach["still_timeout"]
        self._log("正在等待静止（窗口 %.1fs，位置 %.1fmm，旋转 %.3frad，超时 %.0fs）"
                  % (window, pos_tol * 1000, rot_tol, timeout))
        history = deque()
        started = self._clock()
        while True:
            now = self._clock()
            history.append((now, self._arm.pose()))
            while len(history) > 1 and history[1][0] <= now - window + 1e-9:
                history.popleft()
            if history and now - history[0][0] >= window - 1e-9:
                mats = np.stack([T for _, T in history])
                pos_span = float(np.max(mats[:, :3, 3].max(axis=0) - mats[:, :3, 3].min(axis=0)))
                R_ref = mats[0, :3, :3]
                rot_span = 0.0
                for T in mats:
                    cos = (np.trace(R_ref.T @ T[:3, :3]) - 1.0) / 2.0
                    rot_span = max(rot_span, float(np.arccos(np.clip(cos, -1.0, 1.0))))
                if pos_span <= pos_tol and rot_span <= rot_tol:
                    self._log("已稳定（用时 %.1fs，窗口内位置波动 %.2fmm，旋转波动 %.4frad）"
                              % (now - started, pos_span * 1000, rot_span))
                    T_mean = mats[-1].copy()
                    T_mean[:3, 3] = mats[:, :3, 3].mean(axis=0)
                    return T_mean
            if now - started > timeout:
                raise RuntimeError("%.0f 秒内臂未静止，无法采样（是否仍被人扶着？）" % timeout)
            self._sleep(0.02)

    def run(self, object_name, T_predict, predict_source):
        """完成一次示教：确认 → 静止采样 → 夹爪 → correction → 存盘。调用前臂须已处于重力补偿。"""
        if object_name not in self._corrections:
            raise ValueError("未知物体 %r，可选：%s" % (object_name, "、".join(sorted(self._corrections))))
        self._log("=" * 60)
        self._log("拖动示教：%s（方案：%s，预测位姿来源：%s）" % (object_name, self._method, predict_source))
        self._log("=" * 60)

        self._input("手拖机械臂到抓取位姿（夹爪对准物体），到位后松手，回车开始采样: ")
        T_taught = self.wait_still()

        width = self._ask_gripper()
        if width is not None:
            self._arm.set_gripper_width(width)
            self._log("夹爪宽度已下发：%.1f mm" % (width * 1000))

        T_correction = np.linalg.inv(np.asarray(T_predict, dtype=np.float64)) @ T_taught
        self._print_pose("T_predict（预测）", T_predict)
        self._print_pose("T_taught（示教）", T_taught)
        self._print_pose("T_correction", T_correction)
        self._save(object_name, np.asarray(T_predict, dtype=np.float64), T_taught, T_correction,
                   width, predict_source)
        return T_correction

    def _ask_gripper(self):
        raw = self._input("夹爪 [o]张开 / [c]夹紧 / 回车跳过: ").strip().lower()
        if raw == "o":
            return self._gripper["gripper_max_width"]
        if raw == "c":
            return 0.0
        return None

    def _print_pose(self, label, T):
        pos = T[:3, 3]
        self._log("%s: pos=[%.4f, %.4f, %.4f]" % (label, pos[0], pos[1], pos[2]))

    def _save(self, object_name, T_predict, T_taught, T_correction, gripper_width, predict_source):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        record_dir = self._records_root / ("%s%s_%s" % (self._record_prefix, object_name, stamp))
        record_dir.mkdir(parents=True, exist_ok=True)
        np.save(record_dir / self._correction_filename, T_correction)
        np.save(record_dir / "T_predict.npy", T_predict)
        np.save(record_dir / "T_taught.npy", T_taught)
        with open(record_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "object": object_name,
                "method": self._method,
                "timestamp": stamp,
                "predict_source": predict_source,
                "gripper_width": None if gripper_width is None else float(gripper_width),
                "note": "运行时 target = T_predict_runtime @ T_correction；位姿均在方舟自报坐标系下",
            }, f, ensure_ascii=False, indent=2)

        standard = Path(self._corrections[object_name])
        standard.parent.mkdir(parents=True, exist_ok=True)
        np.save(standard, T_correction)
        if self._method != "geometric":
            # ICP 方案运行时的对称性消歧要和示教时的预测位姿比较
            np.save(standard.with_name("%s_reference.npy" % standard.stem), T_predict)

        with open(record_dir / "summary.txt", "w", encoding="utf-8") as f:
            f.write("拖动示教记录 - %s\n时间: %s\n方案: %s\n预测位姿来源: %s\n\n"
                    % (object_name, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self._method, predict_source))
            for label, T in (("T_predict", T_predict), ("T_taught", T_taught), ("T_correction", T_correction)):
                f.write("%s:\n%s\n\n" % (label, np.array2string(T, precision=6)))

        self._log("已保存：")
        for path in sorted(record_dir.iterdir()):
            self._log("  %s" % path)
        self._log("  %s（标准位置，抓取节点直接使用）" % standard)
