# GO2 + ARX X5 真机代码（ROS2 Foxy / Jetson Orin NX）

本仓库为 **Unitree Go2 + ARX（方舟无限）X5 六轴机械臂（2023 版）** 的真机部署版本，运行在赛方 Jetson Orin NX（Ubuntu 20.04 + **ROS2 Foxy** + CycloneDDS）上。以赛方官方真机 demo（`Go2.zip`）和官方 SDK（`ARX_X5.zip`）为**未改动的基线**，接入我们自己的算法：

- **`go2_brain`**（原 go2_scale 改名）：任务调度。大模型不在本机——任务路由和 BBOX 检测都是 HTTP 请求发给 DGX Spark 服务器上的九格模型（FM9G4B-V + LoRA）。
- **`go2_arm`**（原 go_arm 改名）：机械臂视觉抓取、拖动示教、调试与执行器，走**官方臂控制链路**。
- **没有巡线**（`go2_control` 不移植，真机不做巡线任务）；导航用官方 `go2_nav`（Nav2），之后由队友的导航替换。

---

## 一、目录结构

```text
jezetek/
├── ARX_X5/                       # 方舟官方 SDK（不修改；X5_ws 里有 X5Controller、消息定义、tcp_all.py）
├── Go2/                          # 赛方官方真机 demo 工作区（不修改官方包）
│   ├── src/
│   │   ├── go2_arm/              # 【我们的】抓取、拖动示教、调试、上电核对、夹爪、采点云
│   │   │   ├── config/
│   │   │   │   ├── go_arm.yaml   # 唯一配置文件（硬件、官方 Home/手眼、抓取与几何法参数）
│   │   │   │   ├── templates/    # 物体点云模板（.ply，仿真模板，待换真实物资）
│   │   │   │   └── corrections/  # 拖动示教生成的修正矩阵（icp/ 与 geometric/，初始为空）
│   │   │   ├── modules/          # 抓取算法模块（config、pose_estimate、geometric、arm、ros2）
│   │   │   ├── scripts/          # ROS2 Python 入口（抓取/示教/调试/上电核对/夹爪/采点云/wait_ros）
│   │   │   ├── src/go2_grasp.cpp # C++ 抓取动作序列节点（经官方链路发 /arm/target_pose）
│   │   │   ├── srv/BBoxDetect.srv
│   │   │   └── launch/real_arm.launch.py
│   │   ├── go2_brain/            # 【我们的】调度节点：stdin 指令 → 服务器解析 → 导航/抓取分发
│   │   └── go2_nav/              # 官方导航（Nav2），队友导航就绪后替换
│   └── data/go_arm/              # 运行产物（日志、调试图、示教记录，已忽略不入 git）
├── tools/mock_vlm_server.py      # 假大模型服务器（stdlib 实现，无依赖，联调调度链路用）
├── tools/vlm_server.py           # 真大模型服务（跑 DGX Spark，见第五节）
├── tools/setup_dgx_spark_env.md  # DGX Spark 环境与服务部署配方（含 tierA 依赖清单）
├── tests/                        # 单元测试 + ROS2 假环境端到端验证（不接硬件）
├── wheels/                       # 离线 Python 轮子（U 盘拷入，build.sh --deps 优先用）
├── env.sh                        # 真机终端环境（工作区 + DDS + .pydeps，每个终端 source 一次）
└── build.sh                      # 一键编译 + 依赖安装
```

---

## 二、编译与运行（真机 NX）

### 1. 环境（每个终端都要）

```bash
source ~/jezetek/env.sh
```

`env.sh` 做三件事：① source Foxy + 官方 X5_ws + Go2 工作区；② 和官方脚本同一套 DDS（CycloneDDS，`CYCLONEDDS_URI` 指向 `~/cyclonedds_ws/cyclonedds.xml`，只走 eth0）；③ 挂上仓库内的 Python 依赖 `.pydeps`（关掉 user site——机器人 `~/.local` 里的 numpy 1.24 会挡住系统库导致 scipy 导入失败）。

**不要 source `~/.bashrc`**（里面有交互式 read）。

### 2. 编译与依赖

```bash
bash build.sh            # 编译官方机械臂工作区 X5_ws + go2_arm、go2_brain
bash build.sh --all      # 连 Go2 官方包一起编（底盘/雷达/导航，跑导航前需要）
bash build.sh --deps
     # 装依赖到 .pydeps：优先用 wheels/ 里的本地轮子离线装（机器人联网极慢，~35KB/s）
```

依赖清单：numpy 1.24.4 + scipy 1.10.1 + open3d 0.16.0（NX 上 PyPI 最高只有 0.16.0 的 cp38 aarch64）+ plotly + dash（open3d 顶层 import 需要）。**离线安装流程：本机 `pip download --platform manylinux2014_aarch64 --python-version 38 --only-binary=:all: -d /tmp/wheels <包名>` → U 盘拷到 `~/jezetek/wheels/` → `bash build.sh --deps`。**

### 3. CAN 上电（一次性，机械臂上电前）

```bash
# 官方启动脚本：起 slcand（/dev/arxcan1 → can1）并掉线自动重启；会一直循环，放着别关
sudo bash ~/jezetek/ARX_X5/ARX_CAN/arx_can/arx_can1.sh
```

**注意：这个脚本只把 CAN 网卡拉起来，与机械臂状态（mode）无关。** 

### 3.1 机械臂状态（mode）速查

方舟 SDK 枚举（`InterfacesThread.hpp`），按 `/arm_cmd` 的 `mode` 字段下发：

| mode | 名称 | 含义 | 我们链路里谁在什么时候切 |
|---|---|---|---|
| 0 | SOFT | 松力，臂完全无力 | 库内默认初始态 |
| 1 | GO_HOME | 回官方配置的 `go_home_position` | X5Controller 手柄按键可触发；我们的代码不直接用 |
| 2 | PROTECT | 保护态（异常/过流自锁） | 库自动进入，不主动用 |
| 3 | G_COMPENSATION | 重力补偿，人手可拖（拖动示教） | `drag_teach_node` 流程中段；**插值节点 Ctrl-C 退出时也会自动发**（停链路后臂会变软，扶住） |
| 4 | END_CONTROL | 末端 xyzrpy 位姿控制 | 调试工具（`grasp_debug_node`、`commissioning_check`、`drag_teach_node` 回 Home）和正式抓取链路都用它，指令经插值节点限速 |
| 5 | POSITION_CONTROL | 关节位置保持（臂变无法拖动） | `drag_teach_node` 收尾；`commissioning_check` 夹爪测试；launch 启动后 `go2_grasp` 先钉住当前位姿 |

两条上电/协议行为（2026-12-06 真机实测）：

- **X5Controller 上电夹爪自动收到最紧**（库初始化行为）；夹爪全闭 = 刻度 0，抓握闭合 = 1.4（故意留缝）。**1.4 是赛方真机 demo 的经验值**（`Go2/src/go_arm/src/go2_grasp.cpp:85` 的 `kOpen=5.0 / kClose=1.4`，官方抓手电筒/手雷/烟雾弹调出来的），我们的 `gripper_close_cmd: 1.4` 直接沿用；实物示教时若夹不住/夹太紧再微调该值。
- **每条 `/arm_cmd` 必须携带夹爪值**（控制器每次回调都 `setCatch`），我们调试工具发的指令默认携带张开 5.0——所以切模式/小步测试后夹爪会自动张开，属预期。

### 4. 正式运行

```bash
# 终端 1：臂链路 + 相机 + 抓取执行器（顺序见 launch 内部：X5Controller→插值→visual_grasp→go2_grasp→RealSense→视觉节点）
ros2 launch go2_arm real_arm.launch.py
# 可选参数：start_camera:=false（不起 RealSense，仅调试臂链路）

# 终端 2：调度节点（连接 DGX Spark 上的九格模型服务）
ros2 run go2_brain go2_brain.py --ros-args -p vlm_url:=http://<服务器IP>:8000
# 环境变量 VLM_SERVER_URL 也可以指定，默认 http://127.0.0.1:8000

# 终端 1 里逐条输入指令（一个任务结束后才收下一条）：
#   导航到手电筒桌子 / 抓取手电筒 / 抓取手雷 ...
```

### 5. 上电核对 / 示教 / 调试（单工具，不需要调度节点）

先起调试链路：CAN、X5Controller、官方插值节点、RealSense、go2_brain（提供 bbox 服务），各占一个 tmux 窗口。进入会话后在 `can` 窗口输 sudo 密码，其余窗口自动依次启动；`tools` 窗口等整条链路就绪后给出一个 source 好 `env.sh` 的终端，在那里跑下面的工具。

```bash
bash ~/jezetek/Go2/src/go2_arm/scripts/start_debug_chain.sh          # --help 看选项
```

```bash
ros2 run go2_arm commissioning_check.py                  # 只读监控 /arm_status（end_pos / joint_vel）
ros2 run go2_arm commissioning_check.py --step-z 0.03    # 小步验证 z 轴方向与 mode=4
ros2 run go2_arm commissioning_check.py --test-gripper   # 夹爪张开→闭合→张开
ros2 run go2_arm commissioning_check.py --home           # 回 home_pose（经插值节点限速）

ros2 run go2_arm drag_teach_node.py --object 手电筒      # 拖动示教
ros2 run go2_arm grasp_debug_node.py --object 烟雾弹     # 抓取调试：走到抓取点 → 回车闭合夹爪 → 回车抬升并回 Home
ros2 run go2_arm gripper_control.py                      # 交互控制夹爪（需要 go2_grasp 在跑，发 /gripper/target）
ros2 run go2_arm save_pointcloud.py                      # 采集真实物体点云模板
```

> 注意：`commissioning_check` / `drag_teach_node` / `grasp_debug_node` 的指令都经**官方插值节点**限速（发 `/arm_cmd_li`），所以需要 X5Controller 和 `robot_cmd_interpolation_node` 在跑，运动速度和正式链路一样（末端 0.15 m/s）。不要和 `real_arm.launch.py` 同时开：官方 `visual_grasp` 会不停地发 mode=4，打断拖动示教，`go2_grasp` 会盖掉调试节点的目标。确实需要不限速直发时加 `--ros-args -p arm_backend:=direct`，这时必须先停掉插值节点。`gripper_control` 需要 `go2_grasp` 在跑。

### 6. 本地自动化测试（不接硬件）

```bash
# 纯算法与配置单元测试
python3 -m unittest discover -s tests -p "test_*.py" -v

# ROS2 假环境端到端（先 source env.sh；默认 ROS_DOMAIN_ID=42 隔离）
python3 tests/ros2_dryrun_go_arm.py    # 5 步：插值节点没起时报错/示教/调试（含闭合夹爪）/抓取状态机/回位后二次抓取
python3 tests/ros2_dryrun_brain.py     # 6 步：HTTP 解析/BBOX 服务/导航/抓取/输入循环/服务器挂掉
```

`ros2_dryrun_go_arm.py` 会起**真的**官方 `robot_cmd_interpolation_node` 和 C++ `go2_grasp`，机械臂、相机、BBOX 服务是假的。
运行前本 ROS 域里不能有别的插值节点，否则测试一开始就报错。

2026-12-10 状态：67 单测和 `ros2_dryrun_go_arm.py` 5 步在本机 ROS2 Humble 上通过（无硬件）；NX 上的 Foxy 还没重跑，`ros2_dryrun_brain.py` 还是 12-06 的结果。

---

## 三、坐标系与手眼标定约定

1. **全链路统一使用方舟控制器自报坐标系，不做基座换算**：
   - `/arm_status` 的 `end_pos` 为 `[x, y, z, roll, pitch, yaw]`（米、弧度），原点在"全部关节角为 0 时的法兰中心"，rpy 为 **ZYX 内旋**（`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`，经 `Xyzrpy2Isometry` 实测）。
2. **`T_FLANGE_CAM`（`go_arm.yaml` 键 `hand_eye.t_flange_cam`）**：腕部相机光学系在法兰系下的 4×4 位姿，`p_flange = T_flange_cam @ p_cam`。当前填的是**官方 demo 硬编码值**（`Go2/src/go2_yolov8` 里的 `R_`/`T_`），真实复核前先用它。
3. 整条链路（与 `go2_grasp_node.py` 一一对应）：
   ```text
   T_base_flange = /arm_status.end_pos（拍照时刻）
   T_base_cam    = T_base_flange @ T_flange_cam
   几何法: T_base_pred = T_base_cam @ T_cam_obj @ T_obj_tcp
   ICP:    T_base_pred = T_base_cam @ T_cam_grasp
   T_base_goal = T_base_pred @ T_correction（拖动示教修正）
   T_base_goal.z += grasp.z_offset[物体]
   → go2_grasp（C++）转 ZYX rpy → 官方链路 mode=4（Approach → Descent → 闭爪 → 回位/Home）
   ```
4. **机械臂控制**：SDK 无速度接口；限速由官方 `robot_cmd_interpolation_node` 完成（末端 0.15 m/s、旋转 0.6 rad/s、关节 0.5 rad/s，写死）。自研限速轨迹层 `modules/arm/{kinematics,trajectory,executor}.py` 保留待命，仅当官方限速不合规或顿挫时启用（直连模式）。

---

## 四、ROS2 话题与服务一览

| 名称 | 类型 | 方向 | 说明 |
|---|---|---|---|
| `/arm_cmd_li` | `arx5_arm_msg/RobotCmd` | 调试工具（示教/调试/上电核对）→ `robot_cmd_interpolation_node` | 调试工具的指令入口（`arm_backend:=interpolated`） |
| `/arm_cmd` | `arx5_arm_msg/RobotCmd` | `robot_cmd_interpolation_node` → `X5Controller` | 插值节点限速后的指令；只有显式选 `arm_backend:=direct` 时调试工具才直接发它 |
| `/arm_status` | `arx5_arm_msg/RobotStatus` | `X5Controller` → 各节点 | 方舟反馈（`end_pos`/`joint_pos`/`joint_vel`） |
| `/end_effector/pose` | `std_msgs/Float32MultiArray` | 插值节点 → visual_grasp | 限速后的末端目标 xyzrpy |
| `/arm/target_pose` | `std_msgs/Float32MultiArray` | `go2_grasp`(C++) → visual_grasp | 官方链路入口，xyz+rpy（米/弧度） |
| `/arm/target_gripper` | `std_msgs/Float32` | `go2_grasp`(C++) → visual_grasp | 夹爪刻度 0~5（开 5.0 / 闭 1.4） |
| `/arm_end_pose_quaternion` | `std_msgs/Float64MultiArray` | `go2_grasp_node` → `go2_grasp` | `[x,y,z,qx,qy,qz,qw]`（方舟坐标系） |
| `/pick_place_result` | `std_msgs/Bool` | `go2_grasp` → `go2_grasp_node` | 动作序列执行结果 |
| `/go2_arm/go_home` | `std_srvs/Trigger` | `go2_grasp_node` → `go2_grasp` | 抓取前强制回 Home（busy 时拒绝） |
| `/grasp_command` | `std_msgs/String` | `go2_brain` → `go2_grasp_node` | 如 `"抓取手电筒"` |
| `/grasp_result` | `std_msgs/Bool` | `go2_grasp_node` → `go2_brain` | 整次抓取任务结果 |
| `/gripper/target` | `std_msgs/Float32` | `gripper_control.py` → `go2_grasp` | 手动夹爪开口宽度（米），重发上一末端目标、不打断运动 |
| `/fm9g_bbox_detect` | `go2_arm/srv/BBoxDetect` | go2_arm 各节点 → `go2_brain`（转 HTTP） | 九格模型 BBOX 检测服务 |
| `/go2_brain/log` | `std_msgs/String` | `go2_brain` | 调度日志话题 |
| `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | `go2_brain` → Nav2 | 导航目标，等结果（到达/中止/取消） |
| `/camera/color/image_raw`、`/camera/aligned_depth_to_color/image_raw`、`/camera/color/camera_info` | RealSense | → go2_arm | 腕部眼在手上位姿；深度为对齐后 **16UC1 毫米**（launch 传 `align_depth.enable:=true`） |

---

## 五、大模型服务（DGX Spark，自行实现）

go2_brain 调的九格模型服务跑在 DGX Spark 服务器（192.168.1.126）上，实现在 `tools/vlm_server.py`（`tools/mock_vlm_server.py` 是它的接口行为规范，纯 stdlib 可独立联调）。

- **运行管理**：服务器上 `cd /home/nvidia/jezetek && ./vlm_server.sh start|stop|restart|status|log`（conda 环境 `jezetek`；start 会阻塞到 `/health` 就绪才返回）。日志在 `jezetek/logs/vlm_server.log`，端口 8000。
- **接口**：`GET /health`、`POST /route {"prompt"}→{"response"}`、`POST /bbox {"query","image_jpeg":base64}→{"response"}`；BBOX 输出 `<box>x1 y1 x2 y2</box>`（0~1000 归一化，`parse_bbox_from_text` 可直接解析）。
- **模型**：FM9G4B-V 基座 + BBOX LoRA（`finetune/output_combined_lora_v5/checkpoint-1500`），/route 与 /bbox 都走 LoRA；调用方式与 `finetune/test_bbox_inference.py` 完全一致（裸 `chat()`，模型默认参数）。
- **部署配方**：`tools/setup_dgx_spark_env.md` + `tools/requirements_dgx_spark_tierA.txt`。注意 GB10 是 aarch64+sm_121，必须 torch 2.9.1+cu130 wheel，官方 FM9G requirements.txt 不能原样装。
- **真机连接**：`ros2 run go2_brain go2_brain.py --ros-args -p vlm_url:=http://192.168.1.126:8000`（或环境变量 `VLM_SERVER_URL`）。
- **2026-12-06 联调**：路由 5 指令全对（抓取手电筒/手雷/烟雾弹、导航桌子、去终点——别名与终点朝向 0 均正确），bbox 手电筒数据集图输出合法 `<box>`。

---

## 六、真机待确认清单（TODO）

### A. 机械臂上电核对
- [ ] **mode=4 单次下发 vs 2Hz 重发**：观察重发是否顿挫（顿挫则 `goal_republish_hz:=0.0`）
- [ ] **速度合规**：`commissioning_check` 记录 `joint_vel` 峰值，超赛规上限则切自研限速轨迹层
- [ ] **方舟内置 IK 选枝**：大角度运动是否甩肘/翻转

### D. 导航
- [ ] **导航点更新**：建图后替换 `go2_brain/scripts/go2_brain.py` 里 `SYSTEM_PROMPT` 的坐标（当前是仿真值）
- [ ] **队友导航替换**：改 `go2_brain.py` 的 `navigate()` 一个函数即可（入口已收敛）

### E. 系统
- [ ] **抓取时底盘姿态**：狗站姿下臂的可达性；是否需要抓取时锁腿/停止导航
- [ ] **DDS 域**：我们 dry-run 用 `ROS_DOMAIN_ID=42` 隔离；真机正式跑与官方同域（默认 0），确认无冲突
