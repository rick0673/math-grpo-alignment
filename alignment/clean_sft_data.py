import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def is_valid_item(item: Dict[str, Any]) -> bool:
    prompt = item.get("prompt") or item.get("question")
    response = item.get("response") or item.get("answer")
    if not prompt or not response:
        return False
    return item.get("is_correct", True) is not False


def normalize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt": item.get("prompt") or item.get("question"),
        "response": item.get("response") or item.get("answer"),
        "answer": item.get("answer", item.get("gold", "")),
        "source": item.get("source", "math_reasoning"),
    }


def clean_sft_data(input_path: str, output_path: str, max_samples: Optional[int] = None) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    seen = set()
    with output.open("w", encoding="utf-8") as f:
        for item in iter_jsonl(Path(input_path)):
            if not is_valid_item(item):
                continue
            normalized = normalize_item(item)
            key = (normalized["prompt"], normalized["response"])
            if key in seen:
                continue
            seen.add(key)
            f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            kept += 1
            if max_samples and kept >= max_samples:
                break
    print(f"Saved {kept} SFT samples to {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean generated SFT reasoning data.")
    parser.add_argument("--input_file", default="data/gsm8k/train_sft_reason_gsm8k_raw.jsonl")
    parser.add_argument("--output_file", default="data/gsm8k/train_sft_reason_gsm8k_clean.jsonl")
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    clean_sft_data(args.input_file, args.output_file, args.max_samples)
