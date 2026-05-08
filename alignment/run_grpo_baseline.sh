#!/usr/bin/env bash
set -euo pipefail

for LOSS in no_baseline reinforce_with_baseline grpo_clip; do
  RUN_NAME="grpo-math12k-${LOSS}"
  uv run python alignment/train_grpo.py     --loss_type "$LOSS"     --wandb_run_name "$RUN_NAME"     --output_dir "model/$RUN_NAME"     --use_std_normalization     --use_token_level_loss_normalization
 done
