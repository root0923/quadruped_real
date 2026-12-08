#!/usr/bin/env bash
# FM9G4B-V 模型服务 - 本地版（RTX 5090 Laptop，9G conda 环境）
# 与 tools/vlm_server.sh（DGX Spark 版）同接口，复用同一个 vlm_server.py，
# 只是 python 路径、模型/LoRA 目录指向本机。
# 用法: ./vlm_server_local.sh [start|stop|restart|status|log]   （无参数 = start）
#   LoRA 目录默认取 output_lora_real_v1（根目录 adapter_config.json 优先，否则最新 checkpoint-*）；
#   可用环境变量覆盖: VLM_PORT=8000 VLM_LORA_DIR=/path/to/checkpoint-xxx
#   真机 Go2 访问地址: http://<本机局域网IP>:8000
set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$HOME/.miniconda/envs/9G/bin/python"
SERVER="$BASE_DIR/tools/vlm_server.py"
LOG_DIR="$BASE_DIR/logs"
LOG="$LOG_DIR/vlm_server_local.log"
PID_FILE="$BASE_DIR/vlm_server_local.pid"
PORT="${VLM_PORT:-8000}"

MODEL_DIR="$BASE_DIR/FM9G4B-V/model"

# LoRA 优先级：output_lora_real_v1（根目录最终版）> 其最新 checkpoint
DEFAULT_LORA=""
for CAND in "$BASE_DIR/FM9G4B-V/finetune/output_lora_real_v1" ; do
  if [ -f "$CAND/adapter_config.json" ]; then DEFAULT_LORA="$CAND"; break; fi
  LATEST="$(ls -1d "$CAND"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
  if [ -n "$LATEST" ] && [ -f "$LATEST/adapter_config.json" ]; then DEFAULT_LORA="$LATEST"; break; fi
done
LORA_DIR="${VLM_LORA_DIR:-$DEFAULT_LORA}"

[ -x "$PYTHON" ] || { echo "[vlm_server_local] 找不到 $PYTHON，先建好 9G conda 环境"; exit 1; }
[ -f "$SERVER" ] || { echo "[vlm_server_local] 找不到 $SERVER"; exit 1; }
[ -d "$MODEL_DIR" ] || { echo "[vlm_server_local] 找不到模型目录 $MODEL_DIR"; exit 1; }

pid_alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

start() {
  mkdir -p "$LOG_DIR"
  if pid_alive; then
    echo "[vlm_server_local] 已在运行 (PID $(cat "$PID_FILE"))，要重启请用 restart"; return 0
  fi
  rm -f "$PID_FILE"
  echo "[vlm_server_local] LoRA: ${LORA_DIR:-（无，bbox/route 走基座）}"
  echo "[vlm_server_local] 启动中（模型加载约 60 秒）..."
  nohup "$PYTHON" "$SERVER" \
      --model-dir "$MODEL_DIR" \
      --lora-dir "$LORA_DIR" \
      --port "$PORT" >> "$LOG" 2>&1 &
  echo $! > "$PID_FILE"
  for _ in $(seq 1 180); do
    if ! pid_alive; then
      echo "[vlm_server_local] 启动失败，最后日志:"; tail -15 "$LOG" || true; return 1
    fi
    if curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok": true'; then
      local ip
      ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
      echo "[vlm_server_local] 服务就绪: http://127.0.0.1:$PORT  真机访问: http://${ip:-<本机IP>}:$PORT"
      echo "[vlm_server_local] 日志: $LOG"
      return 0
    fi
    sleep 1
  done
  echo "[vlm_server_local] 180 秒内未就绪（进程还在，可能加载慢），稍后用 ./vlm_server_local.sh status 查看"
  return 0
}

stop() {
  if pid_alive; then
    kill "$(cat "$PID_FILE")" 2>/dev/null || true
    for _ in $(seq 1 15); do pid_alive || break; sleep 1; done
    pid_alive && kill -9 "$(cat "$PID_FILE")" 2>/dev/null || true
    rm -f "$PID_FILE"
    echo "[vlm_server_local] 已停止"
  else
    rm -f "$PID_FILE"
    echo "[vlm_server_local] 没有在运行"
  fi
}

status() {
  if pid_alive; then
    echo "[vlm_server_local] 进程运行中 (PID $(cat "$PID_FILE"))"
  else
    echo "[vlm_server_local] 进程未运行"
  fi
  local health
  health="$(curl -s --max-time 3 "http://127.0.0.1:$PORT/health" || true)"
  echo "[vlm_server_local] /health: ${health:-无响应}"
  echo "[vlm_server_local] LoRA: ${LORA_DIR:-（无）}"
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
