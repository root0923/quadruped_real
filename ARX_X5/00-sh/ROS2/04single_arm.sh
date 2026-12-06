#!/bin/bash
workspace=$(pwd)
source ~/.bashrc
if ! command -v tmux &> /dev/null; then
    echo "错误: tmux 未安装。请运行 'sudo apt install tmux' 并重试。"
    exit 1
fi
tmux kill-session -t can 2>/dev/null || true
tmux kill-session -t ros2_launch 2>/dev/null || true
tmux kill-session -t rqt 2>/dev/null || true

tmux new-session -d -s can "cd ${workspace}; cd ../..; cd ARX_CAN/arx_can; sudo ./arx_can1.sh; exec sudo bash"

# tmux new-session -d -s ros2_launch "cd ${workspace}; cd ../..; cd ROS2/X5_ws; source install/setup.bash && ros2 launch arx_x5_controller open_single_arm.launch.py; exec bash"

echo "会话创建完成：can, ros2_launch, rqt"
echo "附加到 'can' 会话中... 使用 Ctrl+B s 切换会话。"
tmux attach-session -t can
