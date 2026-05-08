import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


def extract_number(text: str) -> Optional[float]:
    matches = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(matches[-1]) if matches else None


def load_gsm8k(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            gold_text = item["answer"].split("####")[-1].strip()
            items.append({"question": item["question"], "gold": extract_number(gold_text)})
            if limit and len(items) >= limit:
                break
    return items


def build_prompt(question: str) -> str:
    return "Solve the math problem step by step and put the final answer in <answer>...</answer>.\n\n" + question


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    samples = load_gsm8k(args.data_path, args.max_samples)
    records = []
    correct = 0
    for item in samples:
        completion = client.completions.create(model=args.model, prompt=build_prompt(item["question"]), temperature=0.0, max_tokens=args.max_tokens)
        response = completion.choices[0].text
        pred = extract_number(response)
        is_correct = pred is not None and item["gold"] is not None and abs(pred - item["gold"]) < 1e-6
        correct += int(is_correct)
        records.append({**item, "prediction": pred, "response": response, "is_correct": is_correct})
    metrics = {"accuracy": correct / max(len(samples), 1), "num_samples": len(samples)}
    if args.output_file:
        output = Path(args.output_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"metrics": metrics, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a vLLM endpoint on GSM8K.")
    parser.add_argument("--data_path", default="data/gsm8k/test.jsonl")
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--api_key", default="empty")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--output_file", default="result/gsm8k_eval.json")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
