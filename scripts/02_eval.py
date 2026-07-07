"""Evaluate exact-match accuracy before and/or after training.

Examples:
  python scripts/02_eval.py --model Qwen/Qwen2.5-0.5B-Instruct   # before
  python scripts/02_eval.py --model checkpoints/grpo             # after
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from src.data import load_jsonl
from src.eval import evaluate
from src.model import DEFAULT_MODEL, load_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact-match eval.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="HF model id or local checkpoint dir (e.g. checkpoints/grpo).",
    )
    parser.add_argument("--eval-file", type=str, default="data/eval.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--label", type=str, default="", help="tag for output")
    args = parser.parse_args()

    load_dotenv()

    eval_items = load_jsonl(args.eval_file)
    tokenizer, policy, _reference, device = load_models(args.model)

    result = evaluate(
        tokenizer, policy, eval_items, device, max_new_tokens=args.max_new_tokens
    )

    label = args.label or args.model
    print(f"[{label}]")
    print(f"  eval items      : {result.n}")
    print(f"  exact-match acc : {result.accuracy:.3f} ({result.n_correct}/{result.n})")
    print(f"  formatted answer: {result.n_formatted}/{result.n}")


if __name__ == "__main__":
    main()
