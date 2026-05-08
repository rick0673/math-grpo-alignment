import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from vllm import LLM, SamplingParams

from alignment.drgrpo_grader import r1_zero_reward_fn


def load_eval_data(path: str, prompt_template: str, limit: Optional[int] = None) -> List[Dict[str, str]]:
    data_path = Path(path)
    items: List[Dict[str, str]] = []
    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
        for _, row in df.iterrows():
            question = str(row.get("problem", row.get("question", "")))
            answer = str(row.get("answer", ""))
            if question:
                items.append({"prompt": prompt_template.replace("{question}", question), "gold": answer})
            if limit and len(items) >= limit:
                break
    else:
        with data_path.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                question = item.get("question") or item.get("problem")
                answer = item.get("answer", item.get("gold", ""))
                if question:
                    items.append({"prompt": prompt_template.replace("{question}", question), "gold": str(answer)})
                if limit and len(items) >= limit:
                    break
    return items


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    prompt_template = Path(args.prompt_path).read_text(encoding="utf-8").strip()
    samples = load_eval_data(args.data_path, prompt_template, args.max_samples)
    llm = LLM(model=args.model_id, dtype=args.dtype, gpu_memory_utilization=args.gpu_memory_utilization)
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, stop=["</answer>"], include_stop_str_in_output=True)
    outputs = llm.generate([item["prompt"] for item in samples], sampling)
    records = []
    correct = 0
    for sample, output in zip(samples, outputs):
        response = output.outputs[0].text
        reward = float(r1_zero_reward_fn(response, sample["gold"]))
        correct += int(reward > 0)
        records.append({"prompt": sample["prompt"], "gold": sample["gold"], "response": response, "score": reward})
    metrics = {"accuracy": correct / max(len(records), 1), "num_samples": len(records)}
    if args.output_file:
        output = Path(args.output_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"metrics": metrics, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot evaluation for math reasoning models.")
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--data_path", default="data/math12k/test.parquet")
    parser.add_argument("--prompt_path", default="alignment/prompts/r1_zero.prompt")
    parser.add_argument("--output_file", default="result/zero_shot_math12k.json")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--dtype", default="bfloat16")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
