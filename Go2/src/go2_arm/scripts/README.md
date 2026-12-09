# go2_arm 脚本入口（ROS2 Foxy，真机）

调试 / 示教链路一键启动（CAN、X5Controller、官方插值节点、RealSense、go2_brain，各占一个 tmux 窗口）：
`bash scripts/start_debug_chain.sh`。

| 脚本 | 作用 | 机械臂指令走哪 |
|---|---|---|
| `start_debug_chain.sh` | 调试 / 示教链路一键启动，tmux 会话 `arm_debug`。`tools` 窗口是 source 好 `env.sh` 的终端，在这里跑下面的工具 | — |
| `go2_grasp_node.py` | 抓取视觉主节点：收 `/grasp_command` → 调 `/go2_arm/go_home` 回拍照位 → BBOX 检测 → 点云位姿估计 → teach 修正 → 发目标 | 不发指令，只读 `/arm_status` |
| `go2_grasp`（C++，`src/go2_grasp.cpp`） | 抓取动作序列：Approach → Descent → 闭爪 → 回位；提供 `/go2_arm/go_home` 服务；发 `/pick_place_result` | 官方链路：`/arm/target_pose`、`/arm/target_gripper`（由 `real_arm.launch.py` 启动） |
| `drag_teach_node.py` | 拖动示教：回 Home → 拍照检测 → 预测位姿 → 重力补偿（手拖）→ 静止采样 → 存修正 | 经插值节点：`/arm_cmd_li` |
| `grasp_debug_node.py` | 调试：回 Home → 估计位姿 → 走到目标上方和抓取点 → 回车闭合夹爪 → 回车抬升并回 Home | 经插值节点：`/arm_cmd_li` |
| `commissioning_check.py` | 上电核对：读 `/arm_status` 抄 `home_pose`、测峰值 `joint_vel`、小步验 z 轴与夹爪方向、回 Home | 经插值节点：`/arm_cmd_li` |
| `gripper_control.py` | 夹爪手动控制（`--open/--close/--width/--interactive`），发给 `go2_grasp` | 经 `go2_grasp` |
| `save_pointcloud.py` | 相机点云采集保存（按 `s` 保存，`q` 退出） | 不发指令 |
| `wait_ros.py` | 等待工具：等某个话题有发布者再往下走（launch 和一键脚本用） | — |

"经插值节点"：调试工具把指令发到官方 `robot_cmd_interpolation_node` 的入口 `/arm_cmd_li`，它限速（末端 0.15 m/s）后转给 X5Controller，
所以运动和正式链路一样平滑，重力补偿、位置保持也原样透传。三种后端的区别见 `../modules/ros2/arx_link.py` 的文件头。

调试工具和正式链路不能同时开：官方 `visual_grasp` 会不停地发 mode=4，打断拖动示教；`go2_grasp` 会盖掉调试节点的目标。
确实需要不限速直发时加 `--ros-args -p arm_backend:=direct`，这时必须先停掉插值节点。

一键启动抓取链路（官方臂控制链 + 相机 + 视觉 + 执行器）：`ros2 launch go2_arm real_arm.launch.py`。
调度节点在另一个终端里跑：`ros2 run go2_brain go2_brain.py`。

Python 节点按源码路径运行（脚本按自身位置定位 `modules/` 包），所以工作区要用 `colcon build --symlink-install`。
库代码在 `../modules/`，配置在 `../config/go_arm.yaml`。`teach.sh` 是个人备忘，不是可执行脚本。
