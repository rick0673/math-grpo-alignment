#!/usr/bin/env bash
set -euo pipefail

GPU_ID=${GPU_ID:-0}
THRESHOLD_MB=${THRESHOLD_MB:-2000}
CHECK_INTERVAL=${CHECK_INTERVAL:-120}
COMMAND=${COMMAND:-"uv run python alignment/train_grpo.py"}

while true; do
  CURRENT_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_ID")
  if [ "$CURRENT_USED" -lt "$THRESHOLD_MB" ]; then
    echo "GPU $GPU_ID memory is available: ${CURRENT_USED}MB"
    eval "$COMMAND"
    break
  fi
  echo "GPU $GPU_ID is using ${CURRENT_USED}MB; retrying in ${CHECK_INTERVAL}s"
  sleep "$CHECK_INTERVAL"
 done
