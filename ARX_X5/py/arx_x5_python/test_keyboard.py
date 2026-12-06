from bimanual import SingleArm
from typing import Dict, Any
import numpy as np
import numpy.typing as npt
import curses
import time

arm_config: Dict[str, Any] = {
    "can_port": "can1",
    "type": 0,
}
single_arm = SingleArm(arm_config)

def keyboard_control(stdscr):

    curses.curs_set(0)
    stdscr.nodelay(1)
    stdscr.timeout(10)
    global target_pose
    curses.mousemask(0)
    xyzrpy = np.zeros(6)
    gripper =0
    big_text = [
        "  AAAAA        RRRRR         X   X     ",
        " A     A       R    R         X X      ",
        " AAAAAAA       RRRRR           X       ",
        " A     A       R  R           X X      ",
        " A     A       R   RR        X   X     ",
        " A     A       R    R       X     X    "
    ]

    while True:
        key = stdscr.getch()
        stdscr.clear()
        stdscr.addstr(0, 0, f"EE_POSE: {single_arm.get_ee_pose_xyzrpy()}")
        stdscr.addstr(2, 0, f"JOINT_POS: {single_arm.get_joint_positions()}")
        stdscr.addstr(4, 0, f"JOINT_VEL: {single_arm.get_joint_velocities()}")
        stdscr.addstr(6, 0, f"JOINT_CURR: {single_arm.get_joint_currents()}")
        if key == ord('q'):
            break
        if key == -1:
            continue
        elif key == ord('i'):
            single_arm.gravity_compensation()
            value=single_arm.get_ee_pose_xyzrpy()

        elif key == ord('w'):
            xyzrpy[0] += 0.005
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('s'):
            xyzrpy[0] -= 0.005
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('a'):
            xyzrpy[1] += 0.005
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('d'):
            xyzrpy[1] -= 0.005
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == curses.KEY_UP:
            xyzrpy[2] += 0.005
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == curses.KEY_DOWN:
            xyzrpy[2] -= 0.005
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == curses.KEY_LEFT:
            xyzrpy[1] += 0.005
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == curses.KEY_RIGHT:
             xyzrpy[1] -= 0.005
             single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord(','):
            xyzrpy[5] += 0.02
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('/'):
            xyzrpy[5] -= 0.02
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('m'):
            xyzrpy[3] += 0.02
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('n'):
            xyzrpy[3] -= 0.02
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('l'):
            xyzrpy[4] += 0.02
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('.'):
            xyzrpy[4] -= 0.02
            single_arm.set_ee_pose_xyzrpy(xyzrpy=xyzrpy)
        elif key == ord('c'):
            gripper -= 0.2
            single_arm.set_catch_pos(pos=gripper)
        elif key == ord('o'):
            gripper += 0.2
            single_arm.set_catch_pos(pos=gripper)
        elif key == ord('r'):
            xyzrpy = np.zeros(6)
            single_arm.go_home()
            print('回到原点\n')

        stdscr.refresh()

if __name__ == "__main__":
    curses.wrapper(keyboard_control)
