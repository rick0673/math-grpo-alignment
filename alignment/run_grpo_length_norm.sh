#!/usr/bin/env bash
set -euo pipefail

uv run python alignment/train_grpo.py --wandb_run_name grpo-math12k-sequence-loss --output_dir model/grpo-math12k-sequence-loss --use_std_normalization
uv run python alignment/train_grpo.py --wandb_run_name grpo-math12k-token-loss --output_dir model/grpo-math12k-token-loss --use_std_normalization --use_token_level_loss_normalization
