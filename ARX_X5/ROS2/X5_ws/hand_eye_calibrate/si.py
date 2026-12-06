
import os
import cv2
import numpy as np

np.set_printoptions(precision=8, suppress=True)

images_path = "/home/unitree/ARX_X5/ROS2/X5_ws/hand_eye_calibrate/1"
arm_pose_file = "/home/unitree/ARX_X5/ROS2/X5_ws/hand_eye_calibrate/1/poses.txt"

def quaternion_to_rotation_matrix(q):
    qx, qy, qz, qw = q
    R = np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw,     2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw,     1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw,     2*qy*qz + 2*qx*qw,     1 - 2*qx**2 - 2*qy**2]
    ])
    return R

def invert_transform(R, t):
    R_inv = R.T
    t_inv = -R_inv @ t
    return R_inv, t_inv

def camera_calibrate(images_path):
    print("++++++++++开始相机标定++++++++++++++")
    XX = 8
    YY = 6
    L = 0.024

    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.001)

    objp = np.zeros((XX * YY, 3), np.float32)
    objp[:, :2] = np.mgrid[0:XX, 0:YY].T.reshape(-1, 2)
    objp = L * objp

    obj_points = []
    img_points = []

    for i in range(0, 20):
        image_file = f"{images_path}/{i}.jpg"
        print(f"正在处理第{i}张图片：{image_file}")

        if os.path.exists(image_file):
            img = cv2.imread(image_file)
            print(f"图像大小： {img.shape}")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            ret, corners = cv2.findChessboardCorners(gray, (XX, YY), None)
            if ret:
                cv2.drawChessboardCorners(img, (XX, YY), corners, ret)
                cv2.imshow('Chessboard', img)
                cv2.waitKey(3000)

                obj_points.append(objp)
                corners2 = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
                img_points.append(corners2)
            else:
                print("未检测到角点！")
        else:
            print(f"图片 {image_file} 不存在！")

    cv2.destroyAllWindows()

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, size, None, None)
    print("内参矩阵:\n", mtx)
    print("畸变系数:\n", dist)
    print("++++++++++相机标定完成++++++++++++++")
    return rvecs, tvecs

def process_arm_pose(arm_pose_file):
    R_arm, t_arm = [], []
    with open(arm_pose_file, "r", encoding="utf-8") as f:
        all_lines = f.readlines()
    for line in all_lines:
        vals = [float(v) for v in line.split(',')]
        if len(vals) != 7:
            print("位姿数据格式错误：", line)
            continue
        x, y, z = vals[0], vals[1], vals[2]
        q = vals[3:7]
        R = quaternion_to_rotation_matrix(q)
        t = np.array([x, y, z]).reshape(3, 1)
        R_arm.append(R)
        t_arm.append(t)
    return R_arm, t_arm

def hand_eye_calibrate():
    rvecs, tvecs = camera_calibrate(images_path)
    R_arm, t_arm = process_arm_pose(arm_pose_file)

    R_base2gripper = []
    t_base2gripper = []
    for R_g, t_g in zip(R_arm, t_arm):
        R_inv, t_inv = invert_transform(R_g, t_g)
        R_base2gripper.append(R_inv)
        t_base2gripper.append(t_inv)

    R_cam2board = []
    t_cam2board = []
    for rvec, tvec in zip(rvecs, tvecs):
        R_board, _ = cv2.Rodrigues(rvec)
        R_inv, t_inv = invert_transform(R_board, tvec)
        R_cam2board.append(R_inv)
        t_cam2board.append(t_inv)

    R, t = cv2.calibrateHandEye(R_base2gripper, t_base2gripper, R_cam2board, t_cam2board, cv2.CALIB_HAND_EYE_TSAI)
    print("+++++++++++手眼标定（眼在手外）完成+++++++++++++++")
    return R, t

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

if __name__ == "__main__":
    R, t = hand_eye_calibrate()
    print("旋转矩阵：")
    print(R)
    print("平移向量：")
    print(t)
    quat = rotation_matrix_to_quaternion(R)
    print("转换得到的四元数 [qx, qy, qz, qw]：")
    print(quat)
