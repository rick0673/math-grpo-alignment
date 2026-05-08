#!/usr/bin/env bash
set -euo pipefail

MODEL_ID=${MODEL_ID:-Qwen/Qwen2.5-Math-1.5B}
TRAIN_DATA=${TRAIN_DATA:-data/math12k/train.parquet}
TEST_DATA=${TEST_DATA:-data/math12k/test.parquet}
PROMPT=${PROMPT:-alignment/prompts/r1_zero.prompt}
LR_LIST=${LR_LIST:-"5e-7 1e-6 2e-6"}

for LR in $LR_LIST; do
  RUN_NAME="grpo-math12k-lr-${LR}"
  uv run python alignment/train_grpo.py     --model_id "$MODEL_ID"     --train_data_path "$TRAIN_DATA"     --test_data_path "$TEST_DATA"     --prompt_path "$PROMPT"     --lr "$LR"     --wandb_run_name "$RUN_NAME"     --output_dir "model/$RUN_NAME"     --use_std_normalization     --use_token_level_loss_normalization
 done
