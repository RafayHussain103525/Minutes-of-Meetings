#!/usr/bin/env bash
# Start llama-server with Qwen3-Omni-30B-A3B-Instruct (Thinker-only, Q4_K_M)
# and the Q8_0 audio mmproj on port 11435. Linux/macOS equivalent of
# start_qwen3_omni_server.ps1.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${HOME}/models/qwen3-omni}"
PORT="${PORT:-11435}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$REPO_DIR/logs"
LOG="$LOG_DIR/llama-server-omni.log"
mkdir -p "$LOG_DIR"

MODEL="$MODEL_DIR/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf"
MMPROJ="$MODEL_DIR/mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf"
for file in "$MODEL" "$MMPROJ"; do
  [ -f "$file" ] || { echo "Missing model file: $file" >&2; exit 1; }
done

if curl -fsS "http://127.0.0.1:${PORT}/health" 2>/dev/null | grep -q '"ok"'; then
  echo "llama-server is already serving on port ${PORT}."
  exit 0
fi

nohup "$LLAMA_SERVER" \
  -m "$MODEL" \
  --mmproj "$MMPROJ" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --ctx-size 65536 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --flash-attn on \
  --threads 12 \
  --threads-batch 12 \
  --jinja \
  --no-warmup \
  --load-mode none \
  --parallel 1 > "$LOG" 2>&1 &
echo $! > "$LOG_DIR/llama-server-omni.pid"
echo "Started llama-server PID $(cat "$LOG_DIR/llama-server-omni.pid"); log: $LOG"
