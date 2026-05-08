#!/usr/bin/env bash
set -euo pipefail

uv run python alignment/train_grpo.py --prompt_style r1_zero --prompt_path alignment/prompts/r1_zero.prompt --wandb_run_name grpo-math12k-r1-zero
uv run python alignment/train_grpo.py --prompt_style question_only --prompt_path alignment/prompts/question_only.prompt --wandb_run_name grpo-math12k-question-only
