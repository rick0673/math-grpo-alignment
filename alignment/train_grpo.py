import argparse
import json
import random
from pathlib import Path
from typing import Dict, List
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import wandb
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from alignment.grpo_utils import compute_group_normalized_rewards, grpo_microbatch_train_step, log_generations
from alignment.sft_utils import get_response_log_probs, tokenize_prompt_and_output


def load_math12k_dataset(path: str, prompt_template: str) -> List[Dict[str, str]]:
    df = pd.read_parquet(path)
    rows = []
    for _, row in df.iterrows():
        question = str(row.get("problem", row.get("question", "")))
        answer = str(row.get("answer", ""))
        if question and answer:
            rows.append({"prompt": prompt_template.replace("{question}", question), "gold": answer})
    return rows


def load_gsm8k_dataset(path: str, prompt_template: str) -> List[Dict[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            answer = item.get("answer", "")
            gold = answer.split("####")[-1].strip() if "####" in answer else answer.strip()
            rows.append({"prompt": prompt_template.replace("{question}", item["question"]), "gold": gold})
    return rows


def load_dataset(path: str, prompt_template: str) -> List[Dict[str, str]]:
    if path.endswith(".parquet") or "math12k" in path.lower():
        return load_math12k_dataset(path, prompt_template)
    return load_gsm8k_dataset(path, prompt_template)


def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float) -> LLM:
    with patch("torch.distributed.get_world_size", return_value=1), patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling", return_value=None
    ):
        return LLM(model=model_id, device=device, dtype=torch.bfloat16, enable_prefix_caching=True, gpu_memory_utilization=gpu_memory_utilization, seed=seed)


def sync_policy_to_vllm(policy: AutoModelForCausalLM, llm: LLM) -> None:
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(policy.state_dict().items())


def run_grpo_training(args: argparse.Namespace) -> None:
    assert args.train_batch_size % args.gradient_accumulation_steps == 0
    assert args.rollout_batch_size % args.group_size == 0
    micro_batch_size = args.train_batch_size // args.gradient_accumulation_steps
    prompts_per_rollout = args.rollout_batch_size // args.group_size

    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
    reward_fn = question_only_reward_fn if args.prompt_style == "question_only" else r1_zero_reward_fn
    prompt_template = Path(args.prompt_path).read_text(encoding="utf-8").strip()
    train_data = load_dataset(args.train_data_path, prompt_template)
    eval_data = load_dataset(args.test_data_path, prompt_template)[: args.max_eval_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation).to(args.device)
    policy.gradient_checkpointing_enable()
    optimizer = AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    vllm_inst = init_vllm(args.model_id, args.vllm_device, args.seed, args.vllm_gpu_util)
    eval_sampling = SamplingParams(temperature=0.0, max_tokens=args.sampling_max_tokens, stop=["</answer>"], include_stop_str_in_output=True)
    rollout_sampling = SamplingParams(n=args.group_size, temperature=args.sampling_temperature, max_tokens=args.sampling_max_tokens, min_tokens=args.sampling_min_tokens, stop=["</answer>"], include_stop_str_in_output=True)

    sync_policy_to_vllm(policy, vllm_inst)
    metrics = log_generations(vllm_inst, eval_sampling, [x["prompt"] for x in eval_data], [x["gold"] for x in eval_data], reward_fn, 0, "eval")
    print(f"Initial eval accuracy: {metrics.get('eval/accuracy', 0):.2%}")

    for step in tqdm(range(args.n_grpo_steps), desc="GRPO steps"):
        policy.eval()
        sync_policy_to_vllm(policy, vllm_inst)
        batch_items = random.sample(train_data, prompts_per_rollout)
        prompts = [item["prompt"] for item in batch_items]
        golds = [item["gold"] for item in batch_items]
        outputs = vllm_inst.generate(prompts, rollout_sampling)

        flat_prompts, flat_responses, flat_golds = [], [], []
        for prompt, gold, output in zip(prompts, golds, outputs):
            for candidate in output.outputs:
                flat_prompts.append(prompt)
                flat_responses.append(candidate.text)
                flat_golds.append(gold)

        advantages, raw_rewards, reward_meta = compute_group_normalized_rewards(
            reward_fn=reward_fn,
            rollout_responses=flat_responses,
            repeated_ground_truths=flat_golds,
            group_size=args.group_size,
            advantage_eps=args.advantage_eps,
            normalize_by_std=args.use_std_normalization,
        )
        wandb.log({f"rollout/{k}": v for k, v in reward_meta.items()}, step=step + 1)

        valid_indices = [i for i, (p, r) in enumerate(zip(flat_prompts, flat_responses)) if len(tokenizer.encode(p + r, add_special_tokens=False)) <= args.max_len]
        if not valid_indices:
            print(f"Step {step + 1}: all samples exceeded max_len={args.max_len}; skipped.")
            continue
        if len(valid_indices) < args.train_batch_size:
            valid_indices += np.random.choice(valid_indices, size=args.train_batch_size - len(valid_indices), replace=True).tolist()

        selected_prompts = [flat_prompts[i] for i in valid_indices]
        selected_responses = [flat_responses[i] for i in valid_indices]
        advantages = advantages[valid_indices].to(args.device)
        raw_rewards = raw_rewards[valid_indices].to(args.device)
        tokenized = tokenize_prompt_and_output(selected_prompts, selected_responses, tokenizer)
        input_ids = tokenized["input_ids"].to(args.device)
        labels = tokenized["labels"].to(args.device)
        response_mask = tokenized["response_mask"].to(args.device)

        old_parts = []
        policy.eval()
        with torch.no_grad():
            for start in range(0, input_ids.size(0), micro_batch_size):
                old_parts.append(get_response_log_probs(policy, input_ids[start:start + micro_batch_size], labels[start:start + micro_batch_size])["log_probs"])
        old_log_probs = torch.cat(old_parts, dim=0)

        policy.train()
        optimizer.zero_grad()
        order = torch.randperm(input_ids.size(0), device=args.device)
        for start in range(0, input_ids.size(0), micro_batch_size):
            idx = order[start:start + micro_batch_size]
            log_probs = get_response_log_probs(policy, input_ids[idx], labels[idx])["log_probs"]
            _, meta = grpo_microbatch_train_step(
                policy_log_probs=log_probs,
                response_mask=response_mask[idx],
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                loss_type=args.loss_type,
                raw_rewards=raw_rewards[idx],
                advantages=advantages[idx],
                old_log_probs=old_log_probs[idx],
                cliprange=args.cliprange,
                use_token_level_loss_normalization=args.use_token_level_loss_normalization,
            )
            wandb.log({f"train/{k}": v for k, v in meta.items()}, step=step + 1)
        torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
        optimizer.step()

        if (step + 1) % args.eval_every_steps == 0:
            policy.eval()
            sync_policy_to_vllm(policy, vllm_inst)
            metrics = log_generations(vllm_inst, eval_sampling, [x["prompt"] for x in eval_data], [x["gold"] for x in eval_data], reward_fn, step + 1, "eval")
            print(f"Step {step + 1} eval accuracy: {metrics.get('eval/accuracy', 0):.2%}")

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO alignment training for math reasoning.")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--train_data_path", default="data/math12k/train.parquet")
    parser.add_argument("--test_data_path", default="data/math12k/test.parquet")
    parser.add_argument("--prompt_path", default="alignment/prompts/r1_zero.prompt")
    parser.add_argument("--prompt_style", choices=["r1_zero", "question_only"], default="r1_zero")
    parser.add_argument("--output_dir", default="model/grpo_math12k")
    parser.add_argument("--wandb_project", default="math-grpo-alignment")
    parser.add_argument("--wandb_run_name", default="grpo-math12k")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vllm_device", default="cuda:1")
    parser.add_argument("--vllm_gpu_util", type=float, default=0.85)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--n_grpo_steps", type=int, default=200)
    parser.add_argument("--eval_every_steps", type=int, default=20)
    parser.add_argument("--max_eval_samples", type=int, default=200)
    parser.add_argument("--rollout_batch_size", type=int, default=64)
    parser.add_argument("--train_batch_size", type=int, default=64)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--sampling_temperature", type=float, default=0.7)
    parser.add_argument("--sampling_min_tokens", type=int, default=16)
    parser.add_argument("--sampling_max_tokens", type=int, default=1024)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--advantage_eps", type=float, default=1e-6)
    parser.add_argument("--use_std_normalization", action="store_true")
    parser.add_argument("--loss_type", choices=["no_baseline", "reinforce_with_baseline", "grpo_clip"], default="grpo_clip")
    parser.add_argument("--cliprange", type=float, default=0.2)
    parser.add_argument("--use_token_level_loss_normalization", action="store_true")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    run_grpo_training(parse_args())
