#!/usr/bin/env bash
set -euo pipefail

uv run python alignment/train_grpo.py --wandb_run_name grpo-math12k-no-std --output_dir model/grpo-math12k-no-std --use_token_level_loss_normalization
uv run python alignment/train_grpo.py --wandb_run_name grpo-math12k-std --output_dir model/grpo-math12k-std --use_std_normalization --use_token_level_loss_normalization
