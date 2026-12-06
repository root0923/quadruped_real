
import os
import glob
import cv2
import numpy as np

np.set_printoptions(precision=8, suppress=True)

images_path   = "/home/unitree/ARX_X5/ROS2/X5_ws/1"
arm_pose_file = "/home/unitree/ARX_X5/ROS2/X5_ws/1/poses_euler.txt"

def quaternion_to_rotation_matrix(q):
    qx, qy, qz, qw = q
    return np.array([
        [1 - 2*qy*qy - 2*qz*qz,   2*qx*qy - 2*qz*qw,       2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw,       1 - 2*qx*qx - 2*qz*qz,   2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw,       2*qy*qz + 2*qx*qw,       1 - 2*qx*qx - 2*qy*qy]
    ])

def euler_to_rotation_matrix(euler):
    roll, pitch, yaw = euler

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rz = np.array([
        [cy, -sy, 0],
        [sy,  cy, 0],
        [ 0,   0, 1]
    ])
    Ry = np.array([
        [ cp, 0, sp],
        [  0, 1,  0],
        [-sp, 0, cp]
    ])
    Rx = np.array([
        [1,  0,   0],
        [0, cr, -sr],
        [0, sr,  cr]
    ])

    R = Rz @ Ry @ Rx
    return R

def rotation_matrix_to_euler(R):
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return np.array([roll, pitch, yaw])

def rotation_matrix_to_quaternion(R):
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
    return np.array([qx, qy, qz, qw])

def camera_calibrate(images_path):
    print("++++++++++ 开始相机内参标定 ++++++++++")
    XX, YY, L = 8, 5, 0.026
    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 1e-3)

    objp = np.zeros((XX * YY, 3), np.float32)
    objp[:, :2] = np.mgrid[0:XX, 0:YY].T.reshape(-1, 2) * L

    obj_points = []
    img_points = []
    img_size = None

    image_files = sorted(glob.glob(os.path.join(images_path, '*.jpg')))
    if not image_files:
        raise RuntimeError(f"目录下没有找到任何 jpg 文件: {images_path}")

    for fn in image_files:
        print(f"正在处理图片: {fn}")
        img = cv2.imread(fn)
        if img is None:
            print(f"无法读取文件: {fn}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = gray.shape[::-1]

        ret, corners = cv2.findChessboardCorners(gray, (XX, YY), None)
        if not ret:
            print(f"未检测到角点: {fn}")
            continue

        corners2 = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners2)

        cv2.drawChessboardCorners(img, (XX, YY), corners2, ret)
        cv2.imshow('Chessboard', img)
        cv2.waitKey(500)

    cv2.destroyAllWindows()

    if not obj_points:
        raise RuntimeError("没有任何图片检测到角点，标定失败！")

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )
    print("内参矩阵:\n", mtx)
    print("畸变系数:\n", dist.ravel())
    print("++++++++++ 相机内参标定完成 ++++++++++")
    return rvecs, tvecs

def process_arm_pose(arm_pose_file):
    R_list = []
    t_list = []
    with open(arm_pose_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = [float(v) for v in line.split(',')]
            if len(vals) != 6:
                print(f"位姿行格式错误（需要6个数: x,y,z,roll,pitch,yaw），跳过: {line}")
                continue

            x, y, z = vals[0:3]
            roll, pitch, yaw = vals[3:6]

            R = euler_to_rotation_matrix([roll, pitch, yaw])
            t = np.array([x, y, z]).reshape(3, 1)

            R_list.append(R)
            t_list.append(t)

    if not R_list:
        raise RuntimeError("未读取到任何机械臂位姿，检查 poses.txt")
    return R_list, t_list

def hand_eye_calibrate_eye_in_hand():
    rvecs, tvecs = camera_calibrate(images_path)

    R_gripper2base, t_gripper2base = process_arm_pose(arm_pose_file)

    R_target2cam = []
    t_target2cam = []
    for rv, tv in zip(rvecs, tvecs):
        R_mat, _ = cv2.Rodrigues(rv)
        R_target2cam.append(R_mat)
        t_target2cam.append(tv.reshape(3, 1))

    R_cam2base, t_cam2base = cv2.calibrateHandEye(
        R_gripper2base, t_gripper2base,
        R_target2cam,    t_target2cam,
        method=cv2.CALIB_HAND_EYE_TSAI
    )

    print("++++++++++ 手眼标定（Eye-in-Hand）完成 ++++++++++")
    print("R_cam2base (旋转矩阵):\n", R_cam2base)
    print("t_cam2base (平移向量):\n", t_cam2base.ravel())

    euler = rotation_matrix_to_euler(R_cam2base)
    roll, pitch, yaw = euler
    print("对应欧拉角 [roll, pitch, yaw] (弧度):")
    print(f"roll  = {roll}")
    print(f"pitch = {pitch}")
    print(f"yaw   = {yaw}")

    return R_cam2base, t_cam2base

if __name__ == "__main__":
    hand_eye_calibrate_eye_in_hand()
