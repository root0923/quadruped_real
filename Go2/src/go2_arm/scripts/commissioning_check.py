#!/usr/bin/env python3
"""真臂首次上电核对脚本（ROS2）：读取 /arm_status 并按需做小步运动测试。

直接发 /arm_cmd 给方舟 X5Controller（切不了模式的后端不行），所以只开 X5Controller 时用，
不要同时开官方 visual_grasp 和插值节点。

用途：
  1. 监控 /arm_status（默认只读，不发任何控制指令）：抄录 Home 位姿 end_pos、记录峰值 joint_vel。
  2. --step-z 0.03：在当前位置基础上发一次 mode=4（z 方向小幅移动），验证 z 轴朝向与单次下发是否走完。
  3. --test-gripper：按 go_arm.yaml 的 gripper_open_cmd / gripper_close_cmd 验证开合方向
     （"闭合"发的是抓握值 1.4，故意留缝，不是全闭）。
  4. --mode 3 / --mode 5：切重力补偿（可手拖）/ 关节位置保持，不拍照不估计，
     纯测拖动示教的模式部分。切 3 前请先扶住臂！
  5. --gripper-cmd 0~5：直接下发夹爪刻度（全闭=0，抓握闭合=1.4，张开=5.0），保持当前位姿不动。
  6. --home：回 config/go_arm.yaml 的 pick_and_place_node.home_pose（mode=4 流式下发）。
     速度用 --home-duration 控制：从当前位姿线性插值出路标（0.2s 一个）流式下发，
     X5Controller 单发一条大步长目标不执行，官方 visual_grasp 也是定时重发的路子。
     不是官方 mode=1 的 go_home_position。
"""
import argparse
import sys
import threading
import time
from pathlib import Path

GO_ARM_DIR = Path(__file__).resolve().parent.parent
if str(GO_ARM_DIR) not in sys.path:
    sys.path.insert(0, str(GO_ARM_DIR))

import numpy as np
import rclpy
from rclpy.node import Node

from modules import config as cfg_mod
from modules.ros2 import poses
from modules.ros2.arx_link import ArxLink, BACKEND_DIRECT

MODE_NAMES = {
    0: "SOFT（松力，臂完全无力）",
    1: "GO_HOME（回官方 go_home_position）",
    2: "PROTECT（保护态）",
    3: "G_COMPENSATION（重力补偿，可手拖）",
    4: "END_CONTROL（末端位姿控制）",
    5: "POSITION_CONTROL（关节位置保持）",
}


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", type=float, default=5.0, help="只读监控时长（秒）")
    parser.add_argument("--step-z", type=float, default=0.0, help="在当前位置上沿 z 移动指定米数（安全值 0.02~0.05）")
    parser.add_argument("--test-gripper", action="store_true", help="按配置测试一次夹爪张开→闭合(1.4)→张开")
    parser.add_argument("--mode", type=int, default=None, choices=sorted(MODE_NAMES),
                        help="直接下发机械臂状态模式（3=重力补偿可拖动，5=位置保持；先扶住臂再切 3）")
    parser.add_argument("--gripper-cmd", type=float, default=None, metavar="0~5",
                        help="直接下发方舟夹爪刻度（全闭=0，张开=5.0），保持当前位姿不动")
    parser.add_argument("--home", action="store_true",
                        help="回 config/go_arm.yaml 的 home_pose（mode=4），不是官方 mode=1 回零")
    parser.add_argument("--home-duration", type=float, default=6.0,
                        help="--home 的运动时长（秒），线性插值路标流式下发，越大越慢")
    parsed, ros_args = parser.parse_known_args(args)

    data = cfg_mod.load()
    arm_cfg = cfg_mod.arm_settings(data)

    rclpy.init(args=ros_args)
    node = Node("x5_commissioning_check")
    link = ArxLink(
        node,
        gripper_max_width=arm_cfg["gripper_max_width"],
        gripper_open_cmd=arm_cfg["gripper_open_cmd"],
        gripper_close_cmd=arm_cfg["gripper_close_cmd"],
        backend=BACKEND_DIRECT,
    )
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()

    try:
        st = link.status(timeout=10.0)
        end = [float(v) for v in st.end_pos]
        jpos = [float(v) for v in st.joint_pos[:6]]
        print(f"当前 end_pos (xyzrpy，可直接抄入 home_pose): {[round(v, 5) for v in end]}")
        print(f"当前 joint_pos (rad): {[round(v, 4) for v in jpos]}")

        if parsed.step_z != 0.0:
            if abs(parsed.step_z) > 0.10:
                raise ValueError("安全限制：--step-z 绝对值不得超过 0.10 m")
            T_cur = link.pose()
            T_next = T_cur.copy()
            T_next[2, 3] += parsed.step_z
            input(f"即将沿 z 移动 {parsed.step_z:+.3f} m（mode=4，只发一次）。确认周边无障碍后回车: ")
            peak_vel = np.zeros(6)
            link.move_to(T_next)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 5.0:
                cur_st = link.status()
                peak_vel = np.maximum(peak_vel, np.abs(cur_st.joint_vel[:6]))
                time.sleep(0.02)
            end_after = [float(v) for v in link.status().end_pos]
            print(f"5s 后 end_pos: {[round(v, 5) for v in end_after]}")
            print(f"各关节峰值速度 |joint_vel| (rad/s): {[round(float(v), 3) for v in peak_vel]}")

        if parsed.home:
            target = cfg_mod.home_pose(data)
            T_target = poses.xyzrpy_to_matrix(target)
            start = [float(v) for v in link.status().end_pos]
            period = 0.2
            steps = max(1, int(round(parsed.home_duration / period)))
            input(f"即将用 {parsed.home_duration:.1f}s 匀速回 home_pose {target}"
                  f"（mode=4，{steps} 个路标流式下发）。确认周边无障碍后回车: ")
            for i in range(1, steps + 1):
                a = i / steps
                waypoint = [s + (t - s) * a for s, t in zip(start, target)]
                link.send(4, poses.xyzrpy_to_matrix(waypoint))
                time.sleep(period)
            ok = link.wait_until(T_target, tol=0.02, timeout=30.0, resend_period=0.5, resend=True)
            end_after = [float(v) for v in link.status().end_pos]
            if ok:
                print(f"已到 home_pose。当前 end_pos: {[round(v, 5) for v in end_after]}")
            else:
                print(f"30s 内未进入 2cm 容差。当前 end_pos: {[round(v, 5) for v in end_after]}")

        if parsed.mode is not None:
            # 方舟协议：每条 arm_cmd 必须携带夹爪值（控制器每次都 setCatch），本工具默认携带张开 5.0；
            # X5Controller 上电时夹爪会被库收到最紧，所以切模式指令下发后夹爪会自动张开
            if parsed.mode == 3:
                input("即将切 mode=3（重力补偿，臂会变软；夹爪会张开）。请先用手扶住臂再回车: ")
            else:
                input(f"即将切 mode={parsed.mode}（{MODE_NAMES[parsed.mode]}；夹爪会张开到 5.0）。确认后回车: ")
            # send(mode) 不带位姿：沿用控制器最近反馈的末端位姿和关节角，只切模式不动位置
            link.send(parsed.mode)
            time.sleep(1.0)
            st_after = link.status()
            print(f"已下发 mode={parsed.mode}。当前 end_pos: {[round(float(v), 5) for v in st_after.end_pos]}")

        if parsed.gripper_cmd is not None:
            if not 0.0 <= parsed.gripper_cmd <= 5.0:
                raise ValueError("夹爪刻度必须在 0~5 内（全闭=0，张开=5.0）")
            input(f"即将下发夹爪刻度 {parsed.gripper_cmd}（保持当前位姿不动）。确认无夹伤风险后回车: ")
            link.set_gripper_cmd(parsed.gripper_cmd)
            link.hold()
            time.sleep(1.5)
            print(f"已下发刻度 {parsed.gripper_cmd}。行程两头可分别用 --gripper-cmd 0 / --gripper-cmd 5 验证。")

        if parsed.test_gripper:
            input("即将测试夹爪（张开 → 闭合 → 张开）。确认无夹伤风险后回车: ")
            for tag, width in (("张开", arm_cfg["gripper_max_width"]), ("闭合", 0.0), ("张开", arm_cfg["gripper_max_width"])):
                print(f"下发夹爪：{tag}（width={width:.3f} m）")
                link.set_gripper_width(width)
                link.hold()
                time.sleep(1.5)

        if (parsed.step_z == 0.0 and not parsed.test_gripper and parsed.mode is None
                and parsed.gripper_cmd is None and not parsed.home):
            peak_vel = np.zeros(6)
            t0 = time.monotonic()
            while time.monotonic() - t0 < parsed.duration:
                cur_st = link.status()
                peak_vel = np.maximum(peak_vel, np.abs(cur_st.joint_vel[:6]))
                time.sleep(0.05)
            print(f"{parsed.duration:.1f}s 监控结束，峰值 |joint_vel| (rad/s): {[round(float(v), 3) for v in peak_vel]}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
