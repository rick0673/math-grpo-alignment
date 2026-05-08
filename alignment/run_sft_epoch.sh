#!/usr/bin/env bash
set -euo pipefail

uv run python alignment/train_sft_epoch.py   --model_id Qwen/Qwen2.5-Math-1.5B   --train_data_path data/math12k/train_sft.jsonl   --val_data_path data/math12k/test.jsonl   --wandb_run_name sft-math12k-epoch   --output_dir model/sft-math12k-epoch
