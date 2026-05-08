# 数学推理大模型 GRPO 对齐优化

本项目针对数学推理场景中模型逻辑链构建能力不足、复杂问题答案不稳定的问题，基于 `Qwen2.5-Math-1.5B` 构建 SFT 基准，并通过 GRPO 强化学习对齐优化提升模型在复杂数学问题上的推理准确率与输出稳定性。

项目以 `Math12K` 为主要训练与消融数据集，同时保留 `GSM8K` 的数据处理、训练和评测入口，便于在不同难度数学数据集上复现实验。

## 项目成果

- 基于 `Math12K` 数据集完成 `Qwen2.5-Math-1.5B` 的 SFT 微调，构建数学推理能力基准。
- 设计并实现 GRPO 强化学习对齐流程，通过可验证数学答案奖励优化模型推理链。
- 完成 7 项 GRPO 消融实验：学习率调度、Baseline 机制、长度归一化、标准差归一化、Clip 机制、Batch 策略、提示词敏感性分析。
- 通过 GRPO 对齐优化，模型准确率从初始 `2%` 提升至 `52%`。
- 引入 Baseline 机制后，答案得分从 `30%` 提升至 `61%`。
- 采用 token-level loss 归一化策略后，错误样本冗余长度减少约 `400 token`。

## 技术路线

```text
Qwen2.5-Math-1.5B
  -> Math12K / GSM8K 数据处理
  -> SFT 数学推理格式微调
  -> vLLM 批量 rollout
  -> 数学答案解析与 reward 计算
  -> GRPO 强化学习对齐
  -> 消融实验与 checkpoint 评测
```

核心思路是利用数学题答案可验证的特点，将模型多次采样得到的推理结果映射为奖励信号，再通过组内归一化、clip 约束和长度归一化等策略稳定 GRPO 更新。

## 目录结构

```text
alignment/
  train_sft_step.py              # SFT step 级训练
  train_sft_epoch.py             # SFT epoch 级训练
  train_grpo.py                  # GRPO 强化学习对齐训练
  train_ei_step.py               # Expert Iteration 训练入口
  grpo_utils.py                  # GRPO loss、reward 归一化、clip、日志工具
  sft_utils.py                   # SFT tokenization、loss、评测工具
  drgrpo_grader.py               # 数学答案解析与 reward function
  convert_gsm8k.py               # GSM8K 数据转换
  gen_sft_reason_data.py         # 生成数学推理 SFT 数据
  evaluate_zero_shot.py          # 零样本数学评测
  evaluate_all_checkpoints.py    # 多 checkpoint 批量评测
  run_sft_step.sh                # SFT 实验脚本
  run_grpo_std.sh                # 标准 GRPO 实验
  run_grpo_lr.sh                 # 学习率消融
  run_grpo_baseline.sh           # Baseline 机制消融
  run_grpo_length_norm.sh        # 长度归一化消融
  run_grpo_clip.sh               # Clip 机制消融
  run_grpo_offpolicy.sh          # Batch / off-policy 策略消融
  run_grpo_prompt.sh             # 提示词敏感性分析

scripts/
  evaluate_gsm8k.py              # GSM8K 数学评测

model/
  Qwen2.5-Math-1.5B/             # 本地基础模型目录，不随仓库上传

tests/
  test_sft.py
  test_grpo.py
  test_metrics.py
  test_data.py
```

## 环境准备

推荐使用 Python 3.11 或 3.12，并通过 `uv` 安装依赖：

```bash
uv sync
```

训练 GRPO 时需要 CUDA、FlashAttention、vLLM、Transformers、PyTorch 和 Weights & Biases。模型权重默认放在：

```text
model/Qwen2.5-Math-1.5B
```

`model/`、`data/`、`result/` 等大文件目录已在 `.gitignore` 中排除。

## 数据准备

主要数据路径：

```text
data/math12k/data/train-00000-of-00001.parquet
data/math12k/data/test-00000-of-00001.parquet
data/gsm8k/train.jsonl
data/gsm8k/test.jsonl
data/gsm8k/train_sft_reason_gsm8k_raw.jsonl
```

Math12K 是本项目主要训练和消融数据集，`train_grpo.py` 和各类 `run_grpo_*.sh` 默认围绕 Math12K 配置。GSM8K 主要用于补充验证、快速调试和 SFT 数据构造。

GSM8K 原始数据可转换为 SFT 推理格式：

```bash
uv run python alignment/convert_gsm8k.py
```

生成带推理链的 SFT 数据：

```bash
uv run python alignment/gen_sft_reason_data.py
```

## SFT 微调

SFT 阶段用于让 `Qwen2.5-Math-1.5B` 适应数学推理输出格式，并作为后续 GRPO 强化学习对齐的能力基准。

```bash
bash alignment/run_sft_step.sh
```

示例命令：

```bash
uv run python alignment/train_sft_step.py \
  --model_id model/Qwen2.5-Math-1.5B \
  --train_data_path data/math12k/data/train-00000-of-00001.parquet \
  --val_data_path data/math12k/data/test-00000-of-00001.parquet \
  --prompt_path alignment/prompts/r1_zero.prompt \
  --output_dir result/sft-math12k
```

也可以保留 GSM8K 训练配置：

```bash
uv run python alignment/train_sft_step.py \
  --model_id model/Qwen2.5-Math-1.5B \
  --train_data_path data/gsm8k/train_sft_reason_gsm8k_raw.jsonl \
  --val_data_path data/gsm8k/test.jsonl \
  --prompt_path alignment/prompts/r1_zero.prompt \
  --output_dir result/sft-gsm8k
```

## GRPO 对齐训练

GRPO 训练阶段会对同一数学问题采样多条回答，基于答案正确性和格式约束计算 reward，再进行组内归一化和策略梯度更新。

```bash
bash alignment/run_grpo_std.sh
```

示例命令：

```bash
uv run python alignment/train_grpo.py \
  --model_id model/Qwen2.5-Math-1.5B \
  --train_data_path data/math12k/data/train-00000-of-00001.parquet \
  --test_data_path data/math12k/data/test-00000-of-00001.parquet \
  --prompt_path alignment/prompts/r1_zero.prompt \
  --output_dir result/grpo_std \
  --loss_type grpo_clip \
  --rollout_batch_size 256 \
  --group_size 8 \
  --train_batch_size 256
```

## 消融实验

本项目围绕 GRPO 训练稳定性和推理输出质量设计了 7 类消融实验：

| 实验方向 | 对应脚本 | 目的 |
| --- | --- | --- |
| 学习率调度 | `alignment/run_grpo_lr.sh` | 分析不同学习率对收敛速度和最终准确率的影响 |
| Baseline 机制 | `alignment/run_grpo_baseline.sh` | 降低 reward 方差，提高答案得分稳定性 |
| 长度归一化 | `alignment/run_grpo_length_norm.sh` | 抑制冗长错误推理链 |
| 标准差归一化 | `alignment/run_grpo_std.sh` | 验证组内 reward 标准化对训练稳定性的贡献 |
| Clip 机制 | `alignment/run_grpo_clip.sh` | 限制策略更新幅度，避免训练震荡 |
| Batch 策略 | `alignment/run_grpo_offpolicy.sh` | 比较 batch 构造与采样策略对训练效率的影响 |
| 提示词敏感性 | `alignment/run_grpo_prompt.sh` | 对比 `r1_zero` 与 `question_only` 等 prompt 风格 |

## 评测

零样本评测：

```bash
uv run python alignment/evaluate_zero_shot.py
```

多 checkpoint 批量评测：

```bash
uv run python alignment/evaluate_all_checkpoints.py
```

GSM8K 评测：

```bash
uv run python scripts/evaluate_gsm8k.py
```

关键指标包括：

- `eval/accuracy`：数学答案准确率
- `train/loss`：训练损失
- `train/reward`：平均奖励
- `train/clip_fraction`：clip 触发比例
- `train/response_entropy`：输出分布熵
- 错误样本平均冗余长度

## Prompt 与奖励函数

Prompt 模板位于 `alignment/prompts/`：

- `r1_zero.prompt`：约束模型输出推理链和最终答案，适合复杂数学推理。
- `question_only.prompt`：仅输入问题，用于提示词敏感性对照。
- `zero_shot_system_prompt.prompt`：零样本评测提示。

奖励函数位于 `alignment/drgrpo_grader.py`，主要负责：

- 解析 `<answer>` 中的最终答案。
- 对数字、分数、LaTeX 表达式等数学答案做等价性判断。
- 对格式错误、无法解析或答案错误的样本返回低奖励。
- 为 GRPO 和 Expert Iteration 提供统一的训练信号。

## 测试

```bash
uv run pytest tests/test_sft.py tests/test_grpo.py tests/test_metrics.py tests/test_data.py
```

测试覆盖 SFT 数据处理、GRPO 损失、reward 归一化、response log-prob、mask normalize 和 GSM8K/MATH 评测解析等核心模块。
