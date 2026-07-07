"""Run GRPO training and plot the reward curve to outputs/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from src.data import load_jsonl
from src.model import DEFAULT_MODEL, load_models
from src.reward import RewardWeights
from src.train import GRPOConfig, train


def plot_reward_curve(logs: list[dict], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in logs]
    rewards = [r["mean_reward"] for r in logs]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, rewards, marker="o", markersize=3, linewidth=1.2)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("mean reward")
    ax.set_title("GRPO reward curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    print(f"Saved reward curve to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO training.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--train-file", type=str, default="data/train.jsonl")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--w-correct", type=float, default=1.0)
    parser.add_argument("--w-format", type=float, default=0.5)
    parser.add_argument("--w-malformed", type=float, default=0.5)
    parser.add_argument("--save-dir", type=str, default="checkpoints/grpo")
    args = parser.parse_args()

    load_dotenv()

    train_items = load_jsonl(args.train_file)
    tokenizer, policy, reference, device = load_models(args.model)
    print(f"Loaded {args.model} on {device}; {len(train_items)} train items.")

    config = GRPOConfig(
        group_size=args.group_size,
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        lr=args.lr,
        beta=args.beta,
        max_new_tokens=args.max_new_tokens,
        weights=RewardWeights(
            w_correct=args.w_correct,
            w_format=args.w_format,
            w_malformed=args.w_malformed,
        ),
    )

    logs = train(
        tokenizer,
        policy,
        reference,
        train_items,
        device,
        config=config,
        log_path="outputs/reward_log.jsonl",
    )

    plot_reward_curve(logs, Path("outputs/reward_curve.png"))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved fine-tuned policy to {save_dir}")


if __name__ == "__main__":
    main()
