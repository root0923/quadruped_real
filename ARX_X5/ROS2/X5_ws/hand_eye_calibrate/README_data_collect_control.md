# 机械臂数据收集与控制系统

## 功能说明

这个程序整合了机械臂键盘控制和数据收集功能，允许您一边通过键盘控制机械臂移动，一边收集相机图像和机械臂位姿数据。程序会自动保存两种格式的位姿数据，支持两种不同的手眼标定算法。

## 生成的数据文件

### 图像文件
- `0.jpg`, `1.jpg`, ... - 原始相机图像（用于手眼标定）
- `0_info.jpg`, `1_info.jpg`, ... - 带有位姿信息水印的图像

### 位姿数据文件

#### poses.txt - 四元数格式（si.py使用）
格式：`x,y,z,qx,qy,qz,qw`
- 用于 `si.py` 手眼标定程序
- 使用四元数表示旋转

#### poses_euler.txt - 欧拉角格式（hand_eye_calibrate.py使用）
格式：`x,y,z,rx,ry,rz`
- 用于 `hand_eye_calibrate.py` 手眼标定程序
- 使用欧拉角表示旋转

#### 其他数据文件
- `joint_positions.txt` - 关节角度数据
- `end_poses.txt` - 末端位姿数据（欧拉角）
- `tcp_poses.txt` - TCP位姿数据（来自jkrc API）
- `poses_raw.txt` - 完整原始数据备份

## 快捷键指南

### 机械臂控制
- **Q/A** - 关节1（基座旋转）增加/减少
- **W/S** - 关节2（大臂）增加/减少
- **E/D** - 关节3（小臂）增加/减少
- **R/F** - 关节4（手腕）增加/减少
- **T/G** - 关节5（手腕旋转）增加/减少
- **Y/H** - 关节6（手腕弯曲）增加/减少

### 夹爪控制
- **Z/X** - 夹爪张开/闭合
- **C** - 夹爪完全张开
- **V** - 夹爪完全闭合

### 预设位置
- **1** - 回到初始位置
- **2** - 前伸位置
- **3** - 抓取准备位置
- **P** - 打印当前状态信息

### 数据收集
- **空格键** - 保存当前图像和位姿数据
- **Enter键** - 保存当前图像和位姿数据

### 其他
- **+/-** - 增加/减少关节移动步长
- **ESC** - 退出程序

## 使用方法

1. 启动ROS节点
```bash
# 终端1：启动机械臂驱动
ros2 run arx_x5_controller robot_cmd_interpolation_node

# 终端2：启动相机节点（如Realsense）
ros2 run realsense2_camera realsense2_camera_node

# 终端3：运行数据收集程序
cd /home/ling/hand_eye_calibrate
python3 data_collect_with_control.py
```

2. 程序启动后，会显示实时相机画面和控制提示

3. 使用键盘控制机械臂到合适位置

4. 按**空格键**或**Enter键**保存当前数据

5. 数据保存位置：`/home/ling/hand_eye_calibrate/collect_data/`

## 手眼标定

### 方法1：使用 si.py（推荐）
```bash
python si.py
```
- 使用 `poses.txt`（四元数格式）
- 棋盘格参数：8x6 角点，格长 0.024m

### 方法2：使用 hand_eye_calibrate.py
```bash
python hand_eye_calibrate.py
```
- 使用 `poses_euler.txt`（欧拉角格式）
- 棋盘格参数：5x7 角点，格长 0.03m

## 注意事项

1. 确保相机节点正在运行并发布到 `/camera/color/image_raw` 话题
2. 确保机械臂网络连接正常（IP: 10.5.5.100）
3. 保存数据时，请确保机械臂保持静止以获得清晰的图像
4. 收集10-20张不同角度的棋盘格图像进行标定
5. 所有角度值为弧度，位置值为米

## 快捷键冲突解决方案

原 `data_collect.py` 的 `s` 键（保存）和 `q` 键（退出）已作如下调整：
- 数据收集改为：**空格键** 和 **Enter键**
- 退出改为：**ESC键**

这样可以避免与机械臂控制的快捷键冲突。