import argparse
from pathlib import Path

from openai import OpenAI


def build_client(base_url: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key="empty")


def get_model_name(client: OpenAI) -> str:
    try:
        models = client.models.list()
        return models.data[0].id
    except Exception as exc:
        raise RuntimeError(f"Unable to connect to vLLM service: {exc}") from exc


def interactive_chat(base_url: str, prompt_path: str, max_tokens: int, temperature: float) -> None:
    client = build_client(base_url)
    model_name = get_model_name(client)
    prompt_template = Path(prompt_path).read_text(encoding="utf-8")
    print(f"Connected to model: {model_name}")
    print("Type exit or quit to stop.")
    while True:
        user_input = input("\nUser: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        prompt = prompt_template.replace("{question}", user_input)
        try:
            response = client.completions.create(model=model_name, prompt=prompt, max_tokens=max_tokens, temperature=temperature)
            print(f"Assistant: {response.choices[0].text.strip()}")
        except Exception as exc:
            print(f"Request failed: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with a local vLLM math reasoning model.")
    parser.add_argument("--base_url", default="http://localhost:8011/v1")
    parser.add_argument("--prompt_path", default="alignment/prompts/alpaca_sft.prompt")
    parser.add_argument("--max_tokens", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.75)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    interactive_chat(args.base_url, args.prompt_path, args.max_tokens, args.temperature)
