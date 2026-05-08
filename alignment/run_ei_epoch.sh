#!/usr/bin/env bash
set -euo pipefail

uv run python alignment/train_ei_epoch.py   --wandb_run_name expert-iteration-math12k-epoch   --output_dir model/expert-iteration-math12k-epoch
