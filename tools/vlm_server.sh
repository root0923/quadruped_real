#!/usr/bin/env bash
# FM9G4B-V 九格模型服务一键脚本（DGX Spark，jezeteK conda 环境）
# 用法: ./vlm_server.sh [start|stop|restart|status|log]   （无参数 = start）
#   start   启动服务，阻塞到 /health 就绪（模型加载约 60 秒）
#   stop    停止服务
#   status  进程 + 健康状态 + 最近日志
#   log     跟踪日志
set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$HOME/miniconda3/envs/jezetek/bin/python"
SERVER="$BASE_DIR/tools/vlm_server.py"
LOG_DIR="$BASE_DIR/logs"
LOG="$LOG_DIR/vlm_server.log"
PID_FILE="$BASE_DIR/vlm_server.pid"
PORT="${VLM_PORT:-8000}"

[ -x "$PYTHON" ] || { echo "[vlm_server] 找不到 $PYTHON，先装好 jezeteK conda 环境"; exit 1; }
[ -f "$SERVER" ] || { echo "[vlm_server] 找不到 $SERVER"; exit 1; }

pid_alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

start() {
  mkdir -p "$LOG_DIR"
  if pid_alive; then
    echo "[vlm_server] 已在运行 (PID $(cat "$PID_FILE"))，要重启请用 restart"; return 0
  fi
  rm -f "$PID_FILE"
  echo "[vlm_server] 启动中（模型加载约 60 秒）..."
  nohup "$PYTHON" "$SERVER" --port "$PORT" >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
  for _ in $(seq 1 120); do
    if ! pid_alive; then
      echo "[vlm_server] 启动失败，最后日志:"; tail -15 "$LOG" || true; return 1
    fi
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok": true'; then
      echo "[vlm_server] 服务就绪: http://0.0.0.0:$PORT  (日志: $LOG)"
      return 0
    fi
    sleep 1
  done
  echo "[vlm_server] 120 秒内未就绪（进程还在，可能加载慢），稍后用 ./vlm_server.sh status 查看"
  return 0
}

stop() {
  if pid_alive; then
    kill "$(cat "$PID_FILE")" 2>/dev/null || true
    for _ in $(seq 1 15); do pid_alive || break; sleep 1; done
    pid_alive && kill -9 "$(cat "$PID_FILE")" 2>/dev/null || true
    rm -f "$PID_FILE"
    echo "[vlm_server] 已停止"
  else
    rm -f "$PID_FILE"
    echo "[vlm_server] 没有在运行"
  fi
}

status() {
  if pid_alive; then
    echo "[vlm_server] 进程运行中 (PID $(cat "$PID_FILE"))"
  else
    echo "[vlm_server] 进程未运行"
  fi
  local health
  health="$(curl -s --max-time 3 "http://127.0.0.1:$PORT/health" || true)"
  echo "[vlm_server] /health: ${health:-无响应}"
  [ -f "$LOG" ] && { echo "--- 最近日志 ---"; tail -5 "$LOG"; }
  return 0
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; start ;;
  status)  status ;;
  log)     tail -n 50 -f "$LOG" ;;
  *)       echo "用法: $0 [start|stop|restart|status|log]"; exit 1 ;;
esac
