# go2_arm 脚本入口（ROS2 Foxy，真机）

| 脚本 | 作用 | 机械臂指令走哪 |
|---|---|---|
| `go2_grasp_node.py` | 抓取视觉主节点：收 `/grasp_command` → 调 `/go2_arm/go_home` 回拍照位 → BBOX 检测 → 点云位姿估计 → teach 修正 → 发目标 | 不发指令，只读 `/arm_status` |
| `go2_grasp`（C++，`src/go2_grasp.cpp`） | 抓取动作序列：Approach → Descent → 闭爪 → 回位；提供 `/go2_arm/go_home` 服务；发 `/pick_place_result` | 官方链路：`/arm/target_pose`、`/arm/target_gripper` |
| `drag_teach_node.py` | 拖动示教：回 Home → 拍照检测 → 预测位姿 → 重力补偿（手拖）→ 静止采样 → 存修正 | 直发 `/arm_cmd`（切模式只能这样） |
| `grasp_debug_node.py` | 调试：回 Home → 估计位姿 → 走到目标上方和目标点（不闭合夹爪）→ 回车返回 Home | 官方链路（不要和 `go2_grasp` 同时开） |
| `commissioning_check.py` | 上电核对：读 `/arm_status` 抄 `home_pose`、测峰值 `joint_vel`、小步验 z 轴与夹爪方向 | 直发 `/arm_cmd` |
| `gripper_control.py` | 夹爪手动控制（`--open/--close/--width/--interactive`），发给 `go2_grasp` | 经 `go2_grasp` |
| `save_pointcloud.py` | 相机点云采集保存（按 `s` 保存，`q` 退出） | 不发指令 |
| `wait_ros.py` | launch 用的等待工具：等某个话题有发布者再往下走 | — |

一键启动抓取链路（官方臂控制链 + 相机 + 视觉 + 执行器）：`ros2 launch go2_arm real_arm.launch.py`。
调度节点在另一个终端里跑：`ros2 run go2_brain go2_brain.py`。

"官方链路"和"直发 /arm_cmd"的区别见 `../modules/ros2/arx_link.py` 的文件头：
切重力补偿、位置保持这类模式只能直发 `/arm_cmd`，而且要先停掉官方的 `visual_grasp` 和插值节点。

Python 节点按源码路径运行（脚本按自身位置定位 `modules/` 包），所以工作区要用 `colcon build --symlink-install`。
库代码在 `../modules/`，配置在 `../config/go_arm.yaml`。
