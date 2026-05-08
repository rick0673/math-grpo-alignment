import argparse
import json
from pathlib import Path

from alignment.evaluate_zero_shot import evaluate, parse_args as parse_eval_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate every checkpoint under a directory.")
    parser.add_argument("--checkpoint_dir", default="model/grpo_math12k")
    parser.add_argument("--data_path", default="data/math12k/test.parquet")
    parser.add_argument("--prompt_path", default="alignment/prompts/r1_zero.prompt")
    parser.add_argument("--output_file", default="result/checkpoint_eval_summary.json")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--dtype", default="bfloat16")
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    checkpoints = sorted(Path(args.checkpoint_dir).glob("checkpoint-*"))
    summary = []
    for ckpt in checkpoints:
        eval_args = parse_eval_args()
        eval_args.model_id = str(ckpt)
        eval_args.data_path = args.data_path
        eval_args.prompt_path = args.prompt_path
        eval_args.output_file = None
        eval_args.max_samples = args.max_samples
        eval_args.max_tokens = args.max_tokens
        eval_args.gpu_memory_utilization = args.gpu_memory_utilization
        eval_args.dtype = args.dtype
        metrics = evaluate(eval_args)
        summary.append({"checkpoint": str(ckpt), **metrics})
    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved checkpoint summary to {output}")


if __name__ == "__main__":
    main(parse_args())
