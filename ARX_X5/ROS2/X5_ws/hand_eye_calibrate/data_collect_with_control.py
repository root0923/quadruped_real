

import cv2
import numpy as np
import time
import jkrc
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Float32
from arx5_arm_msg.msg import RobotCmd, RobotStatus
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge
import threading
import sys
import select
import termios

class DataCollectWithControl(Node):
    def __init__(self):
        super().__init__('data_collect_with_control')

        self.image_save_path = "/home/unitree/ARX_X5/ROS2/X5_ws/hand_eye_calibrate/1"
        self.count = 0

        self.bridge = CvBridge()
        self.current_image = None
        self.image_available = False

        self.cmd_pub = self.create_publisher(
            RobotCmd,
            'arm_cmd_li',
            10
        )

        self.status_sub = self.create_subscription(
            RobotStatus,
            '/arm_status',
            self.status_callback,
            10
        )

        self.image_sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.image_callback,
            10
        )

        self.current_status = None
        self.running = True

        self.current_joints = [np.pi/2, -np.pi/4, np.pi/4, 0.0, np.pi/2, 0.0]
        self.home_joints = [np.pi/2, -np.pi/4, np.pi/4, 0.0, np.pi/2, 0.0]

        self.joint_step = np.pi / 36
        self.gripper_step = 0.5
        self.current_gripper = 2.5

        self.old_settings = termios.tcgetattr(sys.stdin)

        self.control_mode = False

        self.get_logger().info('数据收集与键盘控制节点已启动')
        self.print_instructions()

    def status_callback(self, msg):
        self.current_status = msg
        if hasattr(msg, 'joint_pos') and len(msg.joint_pos) >= 6:
            self.current_joints = list(msg.joint_pos[:6])

    def image_callback(self, msg):
        try:
            self.current_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.image_available = True
        except Exception as e:
            self.get_logger().error(f'图像转换错误: {e}')
            self.image_available = False

    def print_instructions(self):
        print("\n" + "="*60)
        print("ARX5机械臂数据收集与控制系统")
        print("="*60)
        print("\n机械臂控制 (每次移动{}度):".format(np.degrees(self.joint_step)))
        print("  Q/A - 关节1 (基座旋转)  增加/减少")
        print("  W/S - 关节2 (大臂)      增加/减少")
        print("  E/D - 关节3 (小臂)      增加/减少")
        print("  R/F - 关节4 (手腕)      增加/减少")
        print("  T/G - 关节5 (手腕旋转)  增加/减少")
        print("  Y/H - 关节6 (手腕弯曲)  增加/减少")
        print("\n夹爪控制:")
        print("  Z/X - 夹爪  张开/闭合")
        print("  C/V - 夹爪完全张开/完全闭合")
        print("\n预设位置:")
        print("  1   - 回到初始位置")
        print("  2   - 前伸位置")
        print("  3   - 抓取准备位置")
        print("  P   - 打印当前状态")
        print("\n数据收集:")
        print("  空格 - 保存当前图像和位姿数据")
        print("  Enter- 保存当前图像和位姿数据")
        print("\n其他:")
        print("  +/- - 增加/减少步长")
        print("  ESC - 退出程序")
        print("="*60)

    def get_key(self):
        if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
            return sys.stdin.read(1)
        return None

    def send_command(self, description=""):
        cmd = RobotCmd()
        cmd.header = Header()
        cmd.header.stamp = self.get_clock().now().to_msg()

        cmd.mode = 5
        cmd.joint_pos = list(map(float, self.current_joints))
        cmd.gripper = float(self.current_gripper)
        cmd.end_pos = [0.0] * 6

        self.cmd_pub.publish(cmd)

        if description:
            print(f"\r{description}", end="", flush=True)

    def move_joint(self, joint_id, direction):
        if 0 <= joint_id < 6:
            self.current_joints[joint_id] += direction * self.joint_step
            if joint_id == 0:
                self.current_joints[joint_id] = self.normalize_angle(self.current_joints[joint_id])
            else:
                self.current_joints[joint_id] = np.clip(self.current_joints[joint_id], -np.pi, np.pi)

            print(f"\r关节{joint_id+1}移动到 {np.degrees(self.current_joints[joint_id]):.1f}度", end="", flush=True)
            self.send_command()

    def normalize_angle(self, angle):
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle

    def control_gripper(self, direction):
        self.current_gripper += direction * self.gripper_step
        self.current_gripper = np.clip(self.current_gripper, 0.0, 5.0)
        print(f"\r夹爪位置: {self.current_gripper:.1f}", end="", flush=True)
        self.send_command()

    def set_gripper(self, position):
        self.current_gripper = np.clip(position, 0.0, 5.0)
        print(f"\r夹爪位置: {self.current_gripper:.1f}", end="", flush=True)
        self.send_command()

    def move_to_position(self, position_name, joints):
        self.current_joints = joints.copy()
        print(f"\r移动到{position_name}", end="", flush=True)
        self.send_command()

    def print_status(self):
        print("\n" + "-"*60)
        print("当前状态:")
        print("  关节角度 (度):")
        for i in range(6):
            print(f"    J{i+1}: {np.degrees(self.current_joints[i]):7.2f}")
        print(f"  夹爪位置: {self.current_gripper:.1f}")
        print(f"  步长: {np.degrees(self.joint_step):.1f}度")
        print(f"  已收集数据: {self.count} 组")
        print("-"*60)

    def get_robot_pose(self):
        try:
            robot = jkrc.RC("10.5.5.100")
            robot.login()

            pose = robot.get_tcp_position()[1]
            print(f"\n获取到的机器人位姿：{pose}")
        except Exception as e:
            print(f"\n获取机器人位姿时出错：{e}")
            pose = []
        finally:
            try:
                robot.logout()
            except:
                pass
        return pose

    def euler_to_quaternion(self, roll, pitch, yaw):
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        return [qx, qy, qz, qw]

    def save_data(self):
        print(f"\n保存第 {self.count} 组数据...")

        if not self.image_available or self.current_image is None:
            print("\n警告：没有可用的图像数据！请确保相机节点正在运行。")
            return False

        frame = self.current_image.copy()

        tcp_pose = self.get_robot_pose()

        if self.current_status:
            joint_pos = self.current_status.joint_pos[:6] if len(self.current_status.joint_pos) >= 6 else []
            end_pos = self.current_status.end_pos if len(self.current_status.end_pos) >= 6 else []
            joint_vel = self.current_status.joint_vel[:6] if len(self.current_status.joint_vel) >= 6 else []
            joint_cur = self.current_status.joint_cur[:6] if len(self.current_status.joint_cur) >= 6 else []
        else:
            joint_pos = []
            end_pos = []
            joint_vel = []
            joint_cur = []

        if joint_pos:
            with open(f'{self.image_save_path}joint_positions.txt', 'a+', encoding='utf-8') as f:
                joint_str = ",".join(f"{j:.6f}" for j in joint_pos)
                f.write(f"{self.count},{joint_str}\n")
            print(f"关节位置: {['%.6f' % j for j in joint_pos]}")

        if end_pos:
            with open(f'{self.image_save_path}end_poses.txt', 'a+', encoding='utf-8') as f:
                end_str = ",".join(f"{e:.6f}" for e in end_pos)
                f.write(f"{self.count},{end_str}\n")
            print(f"末端位姿: x={end_pos[0]:.3f}, y={end_pos[1]:.3f}, z={end_pos[2]:.3f}, "
                  f"rx={end_pos[3]:.3f}, ry={end_pos[4]:.3f}, rz={end_pos[5]:.3f}")

        if tcp_pose:
            with open(f'{self.image_save_path}tcp_poses.txt', 'a+', encoding='utf-8') as f:
                tcp_str = ",".join(str(t) for t in tcp_pose)
                f.write(f"{self.count},{tcp_str}\n")
            print(f"TCP位姿: {tcp_pose}")

        if end_pos and len(end_pos) >= 6:
            x, y, z = end_pos[0], end_pos[1], end_pos[2]
            rx, ry, rz = end_pos[3], end_pos[4], end_pos[5]

            with open(f'{self.image_save_path}poses_euler.txt', 'a+', encoding='utf-8') as f:
                euler_str = f"{x:.6f},{y:.6f},{z:.6f},{rx:.6f},{ry:.6f},{rz:.6f}"
                f.write(euler_str + "\n")

            q = self.euler_to_quaternion(rx, ry, rz)

            with open(f'{self.image_save_path}poses.txt', 'a+', encoding='utf-8') as f:
                quaternion_str = f"{x:.6f},{y:.6f},{z:.6f},{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f}"
                f.write(quaternion_str + "\n")

            print(f"欧拉角格式: {euler_str}")
            print(f"四元数格式: {quaternion_str}")

        with open(f'{self.image_save_path}poses_raw.txt', 'a+', encoding='utf-8') as f:
            data_line = f"{self.count},"
            if joint_pos:
                data_line += ",".join(f"{j:.6f}" for j in joint_pos) + ","
            else:
                data_line += "NA,NA,NA,NA,NA,NA,"
            if end_pos:
                data_line += ",".join(f"{e:.6f}" for e in end_pos) + ","
            else:
                data_line += "NA,NA,NA,NA,NA,NA,"
            data_line += f"{self.current_gripper:.6f}"
            f.write(data_line + "\n")

        image_filename = f'{self.image_save_path}{self.count}.jpg'
        cv2.imwrite(image_filename, frame)
        print(f"图像已保存至 {image_filename}")

        info_text = f"Frame: {self.count}\n"
        if joint_pos:
            info_text += f"J: [{joint_pos[0]:.2f}, {joint_pos[1]:.2f}, {joint_pos[2]:.2f}...]\n"
        if end_pos:
            info_text += f"Pos: [{end_pos[0]:.2f}, {end_pos[1]:.2f}, {end_pos[2]:.2f}]\n"
            info_text += f"RPY: [{np.degrees(end_pos[3]):.1f}, {np.degrees(end_pos[4]):.1f}, {np.degrees(end_pos[5]):.1f}]"

        y_offset = 30
        for line in info_text.split('\n'):
            cv2.putText(frame, line, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            y_offset += 25

        info_image_filename = f'{self.image_save_path}{self.count}_info.jpg'
        cv2.imwrite(info_image_filename, frame)

        self.count += 1

        print(f"\n数据已保存:")
        print(f"  - 图像: {image_filename}")
        print(f"  - 带信息图像: {info_image_filename}")
        print(f"  - 关节位置: joint_positions.txt")
        print(f"  - 末端位姿: end_poses.txt")
        print(f"  - TCP位姿: tcp_poses.txt")
        print(f"  - 手眼标定位姿(欧拉角): poses_euler.txt (hand_eye_calibrate.py使用)")
        print(f"  - 手眼标定位姿(四元数): poses.txt (si.py使用)")
        print(f"  - 原始数据: poses_raw.txt")

        return True

    def keyboard_loop(self):
        try:
            tty.setraw(sys.stdin.fileno())

            while self.running and rclpy.ok():
                key = self.get_key()

                if key == '\x1b':
                    self.running = False
                    print("\n退出程序...")
                    break

                elif key == ' ':
                    self.save_data()

                elif key == '\r' or key == '\n':
                    self.save_data()

                elif key == 'q' or key == 'Q':
                    self.move_joint(0, 1)
                elif key == 'a':
                    self.move_joint(0, -1)

                elif key == 'w' or key == 'W':
                    self.move_joint(1, 1)
                elif key == 's':
                    self.move_joint(1, -1)

                elif key == 'e' or key == 'E':
                    self.move_joint(2, 1)
                elif key == 'd':
                    self.move_joint(2, -1)

                elif key == 'r' or key == 'R':
                    self.move_joint(3, 1)
                elif key == 'f':
                    self.move_joint(3, -1)

                elif key == 't':
                    self.move_joint(4, 1)
                elif key == 'g':
                    self.move_joint(4, -1)

                elif key == 'y':
                    self.move_joint(5, 1)
                elif key == 'h':
                    self.move_joint(5, -1)

                elif key == 'z':
                    self.control_gripper(1)
                elif key == 'x':
                    self.control_gripper(-1)

                elif key == 'c':
                    self.set_gripper(5.0)
                elif key == 'v':
                    self.set_gripper(0.0)

                elif key == '1':
                    self.move_to_position("初始位置", self.home_joints)
                elif key == '2':
                    forward_joints = [np.pi/2, np.pi/4, np.pi/2, -np.pi, -np.pi/2, 0.0]
                    self.move_to_position("前伸位置", forward_joints)
                elif key == '3':
                    grasp_joints = [0.0, -np.pi/6, np.pi/3, -np.pi/6, np.pi/2, 0.0]
                    self.move_to_position("抓取准备位置", grasp_joints)

                elif key == 'p':
                    self.print_status()

                elif key == '+' or key == '=':
                    self.joint_step = min(self.joint_step * 1.5, np.pi/18)
                    print(f"\r步长增加到: {np.degrees(self.joint_step):.1f}度", end="", flush=True)
                elif key == '-' or key == '_':
                    self.joint_step = max(self.joint_step / 1.5, np.pi/180)
                    print(f"\r步长减少到: {np.degrees(self.joint_step):.1f}度", end="", flush=True)

                time.sleep(0.05)

        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def run(self):
        print("\n等待机械臂连接...")
        print("等待相机数据...")

        wait_count = 0
        while not self.image_available and wait_count < 50:
            rclpy.spin_once(self, timeout_sec=0.1)
            time.sleep(0.1)
            wait_count += 1

        if not self.image_available:
            print("\n警告：未收到相机数据！请确保相机节点正在运行并发布到 /camera/color/image_raw")
        else:
            print("相机数据接收正常")

        time.sleep(1)

        self.send_command("初始化到初始位置")

        keyboard_thread = threading.Thread(target=self.keyboard_loop)
        keyboard_thread.daemon = True
        keyboard_thread.start()

        cv2.namedWindow('Camera Feed', flags=cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_EXPANDED)

        try:
            while self.running and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.1)

                if self.image_available and self.current_image is not None:
                    display_frame = self.current_image.copy()

                    cv2.putText(display_frame, f'Frame: {self.count}', (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(display_frame, 'Press SPACE or ENTER to save', (10, 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(display_frame, 'ESC to exit', (10, 100),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    if self.current_status:
                        status_text = f"Joints: [{self.current_joints[0]:.2f}, {self.current_joints[1]:.2f}, ...]"
                        cv2.putText(display_frame, status_text, (10, display_frame.shape[0] - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                    cv2.imshow("Camera Feed", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    self.running = False
                    break

        except KeyboardInterrupt:
            self.running = False
            print("\n程序被中断")

        print("\n恢复到安全位置...")
        self.current_joints = self.home_joints.copy()
        self.current_gripper = 2.5
        self.send_command("安全位置")

        cv2.destroyAllWindows()

def main():
    rclpy.init()

    try:
        node = DataCollectWithControl()
        node.run()
    except Exception as e:
        print(f"程序出错: {e}")
    finally:
        try:
            node.destroy_node()
        except:
            pass
        rclpy.shutdown()

if __name__ == "__main__":
    main()
