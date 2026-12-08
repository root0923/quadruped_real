#!/usr/bin/env bash
# 真机 NX（ROS2 Foxy）上的一键编译 + 依赖安装。
#
# 用法：
#     bash build.sh            # 编译官方机械臂工作区 + Go2 工作区里的 go2_arm、go2_brain
#     bash build.sh --all      # 连 Go2 里的官方包一起编（底盘、雷达、导航等，第一次跑导航前需要）
#     bash build.sh --deps     # 只装我们的 Python 依赖到 .pydeps（numpy / scipy / open3d）
#
# 先编官方机械臂工作区：我们的 go2_arm 依赖它的消息包 arx5_arm_msg。
# 一律 --symlink-install：Python 节点按源码路径找 modules/，改脚本不用重新编译。
# 不用 -u：ROS/colcon 的 setup 脚本内部有未预定义变量，set -u 会让 source 直接失败。
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARX_WS="$ROOT/ARX_X5/ROS2/X5_ws"

if [ "${1:-}" = "--deps" ]; then
    mkdir -p "$ROOT/.pydeps"
    # open3d 只能到 0.16.0：PyPI 上没有更新的 cp38 aarch64 版本（NX 是 Python 3.8）。
    # 机器人联网下载很慢（几十 KB/s），优先用 wheels/ 里的本地轮子离线装；
    # open3d 顶层 import 需要 plotly+dash，所以这四个包一个都不能少。
    if ls "$ROOT"/wheels/*.whl >/dev/null 2>&1; then
        pip install --no-deps --no-index --target "$ROOT/.pydeps" \
            "$ROOT"/wheels/numpy-*.whl "$ROOT"/wheels/scipy-*.whl "$ROOT"/wheels/open3d-*.whl \
            "$ROOT"/wheels/plotly-*.whl "$ROOT"/wheels/dash-*.whl "$ROOT"/wheels/typing_extensions-*.whl
        exit $?
    fi
    pip install --target "$ROOT/.pydeps" numpy==1.24.4 scipy==1.10.1 open3d==0.16.0 plotly dash
    exit $?
fi

source /opt/ros/foxy/setup.bash

echo "==> 编译官方机械臂工作区 $ARX_WS"
(cd "$ARX_WS" && colcon build --symlink-install) || exit 1
# shellcheck disable=SC1091
source "$ARX_WS/install/setup.bash"

echo "==> 编译 Go2 工作区"
cd "$ROOT/Go2" || exit 1
if [ "${1:-}" = "--all" ]; then
    colcon build --symlink-install
else
    colcon build --symlink-install --packages-select go2_arm go2_brain
fi
