import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

import torch
import wandb
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from alignment.drgrpo_grader import r1_zero_reward_fn
from alignment.sft_utils import compute_entropy, log_generations, sft_microbatch_train_step, tokenize_prompt_and_output


def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float) -> LLM:
    with patch("torch.distributed.get_world_size", return_value=1), patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling", return_value=None
    ):
        return LLM(model=model_id, device=device, dtype=torch.bfloat16, gpu_memory_utilization=gpu_memory_utilization, seed=seed)


def sync_policy(policy: AutoModelForCausalLM, llm: LLM) -> None:
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(policy.state_dict().items())


def load_jsonl(path: str):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_batch(tokenized_data, batch_size: int, device: str):
    indices = random.sample(range(len(tokenized_data["input_ids"])), batch_size)
    return {key: value[indices].to(device) for key, value in tokenized_data.items()}


def run_sft_experiment(args: argparse.Namespace) -> None:
    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation).to(args.device)
    policy.gradient_checkpointing_enable()
    optimizer = AdamW(policy.parameters(), lr=args.lr)

    train_data = load_jsonl(args.train_data_path)
    if args.dataset_size and args.dataset_size < len(train_data):
        train_data = random.sample(train_data, args.dataset_size)
    tokenized = tokenize_prompt_and_output([item["prompt"] for item in train_data], [item["response"] for item in train_data], tokenizer)

    prompt_template = Path(args.prompt_path).read_text(encoding="utf-8").strip()
    eval_data = load_jsonl(args.val_data_path)[: args.max_eval_samples]
    eval_prompts = [prompt_template.replace("{question}", item.get("question", item.get("problem", ""))) for item in eval_data]
    eval_golds = [item.get("answer", item.get("gold", "")) for item in eval_data]
    vllm_inst = init_vllm(args.model_id, args.vllm_device, args.seed, args.vllm_gpu_util)
    eval_sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, stop=["</answer>"], include_stop_str_in_output=True)

    for step in tqdm(range(args.max_steps), desc="SFT steps"):
        policy.train()
        optimizer.zero_grad()
        loss_total = 0.0
        entropy_total = 0.0
        for _ in range(args.gradient_accumulation_steps):
            batch = get_batch(tokenized, args.micro_batch_size, args.device)
            logits = policy(batch["input_ids"]).logits
            log_probs = torch.gather(torch.log_softmax(logits, dim=-1), -1, batch["labels"].unsqueeze(-1)).squeeze(-1)
            loss, _ = sft_microbatch_train_step(
                policy_log_probs=log_probs,
                response_mask=batch["response_mask"],
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                normalize_constant=1.0,
            )
            loss_total += loss.item() * args.gradient_accumulation_steps
            with torch.no_grad():
                entropy_total += compute_entropy(logits).mean().item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
        optimizer.step()
        wandb.log({"train/loss": loss_total / args.gradient_accumulation_steps, "train/entropy": entropy_total / args.gradient_accumulation_steps}, step=step + 1)

        if (step + 1) % args.eval_every_steps == 0:
            policy.eval()
            sync_policy(policy, vllm_inst)
            metrics = log_generations(vllm_inst, eval_sampling, eval_prompts, eval_golds, r1_zero_reward_fn, step + 1, "eval")
            print(f"Step {step + 1} eval accuracy: {metrics.get('eval/accuracy', 0):.2%}")

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step-based SFT baseline for math reasoning.")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--train_data_path", default="data/math12k/train_sft.jsonl")
    parser.add_argument("--val_data_path", default="data/math12k/test.jsonl")
    parser.add_argument("--prompt_path", default="alignment/prompts/r1_zero.prompt")
    parser.add_argument("--output_dir", default="model/sft_math12k")
    parser.add_argument("--wandb_project", default="math-grpo-alignment")
    parser.add_argument("--wandb_run_name", default="sft-math12k-step")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vllm_device", default="cuda:1")
    parser.add_argument("--vllm_gpu_util", type=float, default=0.85)
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--dataset_size", type=int, default=None)
    parser.add_argument("--eval_every_steps", type=int, default=100)
    parser.add_argument("--max_eval_samples", type=int, default=200)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    run_sft_experiment(parse_args())
