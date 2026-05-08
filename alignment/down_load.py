import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def download_dataset(repo_id: str, local_dir: str, repo_type: str = "dataset") -> None:
    target = Path(local_dir)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, repo_type=repo_type, local_dir=str(target))
    print(f"Downloaded {repo_id} to {target}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Math12K/GSM8K resources from Hugging Face.")
    parser.add_argument("--repo_id", default="AI-MO/NuminaMath-CoT")
    parser.add_argument("--local_dir", default="data/math12k")
    parser.add_argument("--repo_type", default="dataset")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_dataset(args.repo_id, args.local_dir, args.repo_type)
