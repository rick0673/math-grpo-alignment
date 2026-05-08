import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from openai import OpenAI


def iter_math_items(path: Path, limit: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if limit is not None and count >= limit:
                break
            item = json.loads(line)
            question = item.get("question") or item.get("problem")
            answer = item.get("answer", "")
            if question:
                yield {"question": question, "answer": answer}
                count += 1


def build_prompt(question: str) -> str:
    return "Solve the following math problem step by step. Put the final answer inside <answer>...</answer>.\n\nProblem: " + question


def generate_one(client: OpenAI, model: str, item: Dict[str, Any], temperature: float, max_tokens: int) -> Dict[str, Any]:
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": build_prompt(item["question"])}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    response = completion.choices[0].message.content or ""
    return {"prompt": build_prompt(item["question"]), "response": response, "answer": item.get("answer", ""), "source": "generated_sft_reasoning"}


def main(args: argparse.Namespace) -> None:
    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    items = list(iter_math_items(Path(args.input_file), args.limit))
    with output.open("w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(generate_one, client, args.model, item, args.temperature, args.max_tokens) for item in items]
        for future in as_completed(futures):
            f.write(json.dumps(future.result(), ensure_ascii=False) + "\n")
    print(f"Generated {len(items)} SFT reasoning samples at {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SFT reasoning traces for Math12K/GSM8K.")
    parser.add_argument("--input_file", default="data/gsm8k/train.jsonl")
    parser.add_argument("--output_file", default="data/gsm8k/train_sft_reason_gsm8k_raw.jsonl")
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--api_key", default="empty")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
