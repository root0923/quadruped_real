#!/usr/bin/env bash
# =============================================================================
#  调试 / 示教链路一键启动（真机 NX，ROS2 Foxy）
#
#  用法：
#      bash ~/jezetek/Go2/src/go2_arm/scripts/start_debug_chain.sh [--no-attach] [--vlm-url URL]
#          --no-attach     起完不自动进入 tmux 会话
#          --vlm-url URL   go2_brain 的大模型服务地址。默认取环境变量 VLM_SERVER_URL，
#                          没有时用 http://192.168.43.185:8000
#
#  在 tmux 会话 arm_debug 里起下面这些，每个窗口就是平时手敲的那条命令：
#      can      sudo bash ARX_X5/ARX_CAN/arx_can/arx_can1.sh   <- 进入会话后在这个窗口输 sudo 密码
#      arm      等 can1 起来 -> ros2 launch arx_x5_controller open_single_arm.launch.py
#      interp   等 /arm_status -> 官方 robot_cmd_interpolation_node（限速：末端 0.15 m/s）
#      camera   ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true
#      brain    ros2 run go2_brain go2_brain.py（提供 /fm9g_bbox_detect）
#      tools    等整条链路就绪，给出一个已经 source 好 env.sh 的终端，在这里跑调试工具：
#                   ros2 run go2_arm grasp_debug_node.py --object 烟雾弹
#                   ros2 run go2_arm drag_teach_node.py --object 烟雾弹 --method geometric
#                   ros2 run go2_arm commissioning_check.py --home
#
#  注意：
#    · 这条链路里没有官方 visual_grasp 和 go2_grasp。调试工具的指令经 /arm_cmd_li 交给插值节点，
#      别同时开 real_arm.launch.py 或赛方的 ~/mut/start_arx.sh，它们会抢指令。
#    · 停止：进会话后在对应窗口按 Ctrl-C，窗口随之关闭。interp 窗口里的插值节点收到 Ctrl-C 时
#      会让臂进入重力补偿（mode=3），先扶住臂。全部停完后 tmux kill-session -t arm_debug。
#    · 从哪个目录运行都行，路径按脚本自身位置推算。
# =============================================================================

SCRIPT="$(readlink -f "${BASH_SOURCE[0]}")"
GO_ARM_DIR="$(cd "$(dirname "$SCRIPT")/.." && pwd)"
ROOT="$(cd "$GO_ARM_DIR/../../.." && pwd)"
ENV_SH="$ROOT/env.sh"
CAN_SCRIPT="$ROOT/ARX_X5/ARX_CAN/arx_can/arx_can1.sh"
INTERP_NODE="$ROOT/ARX_X5/ROS2/X5_ws/install/arx_x5_controller/lib/arx_x5_controller/robot_cmd_interpolation_node"
WAIT_ROS="$GO_ARM_DIR/scripts/wait_ros.py"
SESSION="arm_debug"
VLM_URL="${VLM_SERVER_URL:-http://192.168.43.185:8000}"
ATTACH="auto"

C_RESET=; C_B=; C_GREEN=; C_YELLOW=; C_RED=
if [ -t 1 ]; then
    C_RESET=$'\033[0m'; C_B=$'\033[1m'
    C_GREEN=$'\033[32m'; C_YELLOW=$'\033[33m'; C_RED=$'\033[31m'
fi
ok()   { printf '  [完成] %s\n' "$*"; }
warn() { printf '  [注意] %s\n' "$*"; }
die()  { printf '\n  [失败] %s\n\n' "$*" >&2; exit 1; }
usage() { awk 'NR > 2 && /^# ={10,}$/ {exit} NR > 2 {sub(/^# ?/, ""); print}' "$SCRIPT"; exit 0; }

# ------------------------------------------------------------ tmux 窗口里跑的

can_is_up() { [[ "$(ip link show can1 2>/dev/null)" == *UP* ]]; }

wait_can() {
    local i=0
    until can_is_up; do
        i=$((i + 1))
        if [ "$i" -ge 300 ]; then
            echo "[start_debug_chain] 等待 can1 超时（300s）：can 窗口里的 sudo 密码输了吗？"
            return 1
        fi
        sleep 1
    done
}

# 紧跟在一条命令后面调用：命令退出后窗口不关，留着看输出，并给一个带环境的 shell
keep_window() {
    local rc=$?
    echo
    echo "[start_debug_chain] 进程已退出（退出码 $rc）。看完输出后输入 exit 关闭本窗口。"
    PS1='[arm_debug] \$ ' exec bash --norc --rcfile "$ENV_SH" -i
}

win_can() {
    sudo bash "$CAN_SCRIPT"; keep_window
}

win_arm() {
    source "$ENV_SH"
    wait_can || keep_window
    ros2 launch arx_x5_controller open_single_arm.launch.py; keep_window
}

win_interp() {
    source "$ENV_SH"
    python3 "$WAIT_ROS" /arm_status 300 || keep_window
    "$INTERP_NODE"; keep_window
}

win_camera() {
    source "$ENV_SH"
    ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true; keep_window
}

win_brain() {
    source "$ENV_SH"
    ros2 run go2_brain go2_brain.py --ros-args -p "vlm_url:=$1"; keep_window
}

win_tools() {
    source "$ENV_SH"
    local step topic name pending=""
    for step in "can1:can1（CAN 网卡）" "/arm_status:X5Controller" "/end_effector/pose:插值节点" \
                "/camera/color/camera_info:RealSense" "/go2_brain/log:go2_brain"; do
        topic="${step%%:*}"
        name="${step#*:}"
        if [ "$topic" = "can1" ]; then
            printf '等待 %s...' "$name"
            if wait_can > /dev/null; then echo " 就绪"; else echo " 超时"; pending="$pending $name"; fi
        else
            printf '等待 %s（%s）...' "$name" "$topic"
            if python3 "$WAIT_ROS" "$topic" 60 > /dev/null 2>&1; then
                echo " 就绪"
            else
                echo " 超时"
                pending="$pending $name"
            fi
        fi
    done
    echo
    if [ -n "$pending" ]; then
        echo "还没就绪：$pending 。去对应窗口看输出，下面的工具启动时会自己等这些。"
    else
        echo "链路就绪。"
    fi
    echo "在这里跑调试工具，例如："
    echo "    ros2 run go2_arm grasp_debug_node.py --object 烟雾弹"
    echo
    PS1='[调试工具] \$ ' exec bash --norc --rcfile "$ENV_SH" -i
}

# ------------------------------------------------------------------------ 主流程

main() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --no-attach) ATTACH=no ;;
            --vlm-url) [ $# -ge 2 ] || die "--vlm-url 后面要跟地址"; VLM_URL="$2"; shift ;;
            -h|--help) usage ;;
            *) die "未知参数 $1（用 --help 看用法）" ;;
        esac
        shift
    done

    command -v tmux > /dev/null 2>&1 || die "没装 tmux：先运行 sudo apt install tmux"
    [ -f "$ENV_SH" ] || die "找不到 $ENV_SH"
    [ -f "$CAN_SCRIPT" ] || die "找不到 $CAN_SCRIPT"
    [ -x "$INTERP_NODE" ] || die "找不到官方插值节点 $INTERP_NODE（先运行 bash $ROOT/build.sh）"
    [ -f "$ROOT/Go2/install/setup.bash" ] || die "Go2 工作区还没编译：先运行 bash $ROOT/build.sh"
    if tmux has-session -t "=$SESSION" 2> /dev/null; then
        die "tmux 会话 $SESSION 已经存在。要重开先停掉它：进会话在各窗口按 Ctrl-C，
       再运行 tmux kill-session -t $SESSION"
    fi

    if command -v curl > /dev/null 2>&1 && ! curl -sf -m 3 "$VLM_URL/health" > /dev/null; then
        warn "大模型服务 $VLM_URL 现在连不上（/health）。bbox 检测会超时，确认笔记本上的 vlm_server 已经启动"
    fi

    local self
    self="bash $(printf '%q' "$SCRIPT")"
    tmux new-session -d -s "$SESSION" -n can "$self __win_can" || die "创建 tmux 会话失败"
    tmux new-window -d -t "$SESSION" -n arm "$self __win_arm"
    tmux new-window -d -t "$SESSION" -n interp "$self __win_interp"
    tmux new-window -d -t "$SESSION" -n camera "$self __win_camera"
    tmux new-window -d -t "$SESSION" -n brain "$self __win_brain $(printf '%q' "$VLM_URL")"
    tmux new-window -d -t "$SESSION" -n tools "$self __win_tools"

    echo
    ok "tmux 会话 $SESSION 已创建，6 个窗口："
    echo "      can     CAN 网卡 can1（在这里输 sudo 密码）"
    echo "      arm     X5Controller"
    echo "      interp  官方插值节点（限速）"
    echo "      camera  RealSense"
    echo "      brain   go2_brain（/fm9g_bbox_detect，大模型服务 $VLM_URL）"
    echo "      tools   跑调试工具的终端，已 source env.sh"
    echo
    echo "  切换窗口：Ctrl-b 再按 n（下一个）、p（上一个）或 w（列表里选）。脱离会话：Ctrl-b d。"
    echo "  tools 窗口会等 can1、X5Controller、插值节点、相机、go2_brain 都就绪才给出提示符。"
    echo
    if [ "$ATTACH" = auto ] && [ -t 0 ]; then
        echo "进入会话。先在 can 窗口输入 sudo 密码，其余窗口会自动依次启动。"
        tmux attach-session -t "$SESSION"
    else
        echo "用这个命令进入会话，先在 can 窗口输入 sudo 密码：tmux attach -t $SESSION"
    fi
}

case "${1:-}" in
    __win_can)    win_can ;;
    __win_arm)    win_arm ;;
    __win_interp) win_interp ;;
    __win_camera) win_camera ;;
    __win_brain)  shift; win_brain "$@" ;;
    __win_tools)  win_tools ;;
    *)            main "$@" ;;
esac
