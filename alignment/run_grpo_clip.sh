#!/usr/bin/env bash
set -euo pipefail

for CLIP in 0.1 0.2 0.3; do
  RUN_NAME="grpo-math12k-clip-${CLIP}"
  uv run python alignment/train_grpo.py     --loss_type grpo_clip     --cliprange "$CLIP"     --wandb_run_name "$RUN_NAME"     --output_dir "model/$RUN_NAME"     --use_std_normalization     --use_token_level_loss_normalization
 done
