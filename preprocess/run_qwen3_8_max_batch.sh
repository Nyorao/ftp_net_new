#!/bin/sh
set -eu

LOG_PATH="/home/zhp/ftp_net_new/preprocess/qwen3_8_max_batch.log"
PID_PATH="/home/zhp/ftp_net_new/preprocess/qwen3_8_max_batch.pid"
PYTHON_BIN="/home/zhp/.conda/envs/mamba/bin/python3.10"
BATCH_SCRIPT="/home/zhp/ftp_net_new/preprocess/qwen3_8_flash_batch.py"

printf '%s\n' "$$" > "$PID_PATH"
{
    printf '\n=== 启动 Qwen3.8-Max：%s ===\n' "$(date '+%F %T %z')"
    printf '启动命令: %s -u %s --model qwen3.8-max --workers 4\n' \
        "$PYTHON_BIN" "$BATCH_SCRIPT"
    printf '运行方式: tmux 会话 qwen3_8_max_batch\n'
    printf '网络设置: 强制 IPv4，连接超时 10 秒\n'
} >> "$LOG_PATH"

set +e
"$PYTHON_BIN" -u "$BATCH_SCRIPT" \
    --model qwen3.8-max \
    --workers 4 >> "$LOG_PATH" 2>&1
exit_code=$?
set -e

printf '退出状态: %s；结束时间: %s\n' \
    "$exit_code" "$(date '+%F %T %z')" >> "$LOG_PATH"
exit "$exit_code"
