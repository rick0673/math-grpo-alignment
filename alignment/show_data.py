import argparse
import json
from pathlib import Path

import pandas as pd


def show_jsonl(path: Path, limit: int) -> None:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= limit:
                break
            print(json.dumps(json.loads(line), ensure_ascii=False, indent=2))


def show_parquet(path: Path, limit: int) -> None:
    df = pd.read_parquet(path)
    print(df.head(limit).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview Math12K/GSM8K data files.")
    parser.add_argument("path")
    parser.add_argument("--limit", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    path = Path(args.path)
    if path.suffix == ".parquet":
        show_parquet(path, args.limit)
    else:
        show_jsonl(path, args.limit)
