#!/usr/bin/env bash
set -euo pipefail

for BATCH in 32 64 128; do
  RUN_NAME="grpo-math12k-batch-${BATCH}"
  uv run python alignment/train_grpo.py     --train_batch_size "$BATCH"     --rollout_batch_size "$BATCH"     --wandb_run_name "$RUN_NAME"     --output_dir "model/$RUN_NAME"     --use_std_normalization     --use_token_level_loss_normalization
 done
