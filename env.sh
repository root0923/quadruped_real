# 我们这套代码在真机 NX（ROS2 Foxy）上的环境。用法：
#     source ~/jezetek/env.sh
#
# 做三件事：
#   1. source 官方机械臂工作区和 Go2 工作区
#   2. 和官方 start_arx.sh / start_nav.sh 用同一套 DDS 配置（CycloneDDS，只走 eth0），否则和导航、官方链路互通不了
#   3. 挂上我们自己的 Python 依赖（numpy / scipy / open3d 配套的一套，装在仓库里的 .pydeps）
# 不要 source ~/.bashrc：里面有个交互式 read。

JEZETEK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/foxy/setup.bash

# ---- DDS：同官方 .grasp_env.sh ----
if [ -f "$HOME/cyclonedds_ws/install/setup.bash" ]; then
    source "$HOME/cyclonedds_ws/install/setup.bash"
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    export CYCLONEDDS_URI="$HOME/cyclonedds_ws/cyclonedds.xml"
fi

# ---- 官方的两个库路径：同官方 .grasp_env.sh ----
export LD_LIBRARY_PATH=/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# ---- 工作区：先官方机械臂，再 Go2（我们的 go2_arm 依赖它的消息包）----
if [ -f "$JEZETEK_ROOT/ARX_X5/ROS2/X5_ws/install/setup.bash" ]; then
    source "$JEZETEK_ROOT/ARX_X5/ROS2/X5_ws/install/setup.bash"
else
    echo "官方机械臂工作区还没编译：先运行 bash $JEZETEK_ROOT/build.sh" >&2
fi
if [ -f "$JEZETEK_ROOT/Go2/install/setup.bash" ]; then
    source "$JEZETEK_ROOT/Go2/install/setup.bash"
else
    echo "Go2 工作区还没编译：先运行 bash $JEZETEK_ROOT/build.sh" >&2
fi

# ---- 我们节点的 Python 依赖 ----
# 机器人的 ~/.local 里有一个 numpy 1.24，会挡住系统 numpy 并让系统 scipy 导入失败；cv_bridge 还必须先 import cv2。
# 所以关掉 user site，用 .pydeps 里配套的一套。只影响 source 了这个文件的终端，不动机器人原有的环境。
if [ -d "$JEZETEK_ROOT/.pydeps" ]; then
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$JEZETEK_ROOT/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
else
    echo "Python 依赖目录不存在（$JEZETEK_ROOT/.pydeps）：运行 bash $JEZETEK_ROOT/build.sh --deps" >&2
fi
