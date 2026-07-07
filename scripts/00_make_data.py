"""Generate the math dataset and write train/eval splits to data/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import generate_dataset, save_jsonl, train_eval_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate math dataset.")
    parser.add_argument("--n", type=int, default=400, help="total items")
    parser.add_argument("--eval-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    items = generate_dataset(args.n, seed=args.seed)
    train_items, eval_items = train_eval_split(
        items, eval_frac=args.eval_frac, seed=args.seed
    )

    out_dir = Path(args.out_dir)
    save_jsonl(train_items, out_dir / "train.jsonl")
    save_jsonl(eval_items, out_dir / "eval.jsonl")

    print(f"Wrote {len(train_items)} train and {len(eval_items)} eval items to {out_dir}/")


if __name__ == "__main__":
    main()
