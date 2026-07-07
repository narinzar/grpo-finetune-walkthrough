"""GRPO training loop.

For each step we take a batch of prompts. For every prompt we sample a group of
G completions, score them with the weighted reward, compute group-relative
advantages, and take one policy-gradient + KL update. Mean reward per step is
logged to outputs/ so it can be plotted as the reward curve.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from tqdm import tqdm

from .data import MathItem, build_prompt
from .grpo import grpo_loss, group_relative_advantages
from .model import (
    format_chat_prompt,
    sample_group,
    token_log_probs,
)
from .reward import RewardWeights, batch_rewards


@dataclass
class GRPOConfig:
    group_size: int = 8
    steps: int = 60
    prompts_per_step: int = 4
    lr: float = 1e-6
    beta: float = 0.04
    max_new_tokens: int = 200
    temperature: float = 0.9
    top_p: float = 0.95
    seed: int = 0
    weights: RewardWeights = field(default_factory=RewardWeights)


def _align_completion_lp(
    token_lp: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Align a (batch, T) completion mask to (batch, T-1) log-prob tensor.

    ``token_lp`` has length seq_len - 1 because it predicts the next token.
    We drop the first mask column so masks line up with predicted tokens.
    """
    return completion_mask[:, 1:].to(token_lp.dtype)


def train(
    tokenizer,
    policy,
    reference,
    train_items: list[MathItem],
    device: str,
    config: GRPOConfig | None = None,
    log_path: str | Path = "outputs/reward_log.jsonl",
) -> list[dict]:
    """Run the GRPO loop. Returns a list of per-step log dicts."""
    if config is None:
        config = GRPOConfig()

    rng = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.lr)

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logs: list[dict] = []

    policy.train()
    n = len(train_items)

    with log_path.open("w", encoding="utf-8") as log_file:
        for step in tqdm(range(config.steps), desc="GRPO steps"):
            # Sample prompts for this step.
            idx = torch.randint(
                low=0, high=n, size=(config.prompts_per_step,), generator=rng
            ).tolist()
            batch_items = [train_items[i] for i in idx]

            step_rewards: list[float] = []
            step_loss_val = 0.0
            step_kl_val = 0.0
            optimizer.zero_grad()

            for item in batch_items:
                user_prompt = build_prompt(item.prompt)
                prompt_text = format_chat_prompt(tokenizer, user_prompt)

                sample = sample_group(
                    tokenizer,
                    policy,
                    prompt_text,
                    group_size=config.group_size,
                    device=device,
                    max_new_tokens=config.max_new_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                )

                gold = [item.answer] * config.group_size
                rewards = batch_rewards(
                    sample.completions_text, gold, config.weights
                )
                step_rewards.extend(rewards)

                rewards_t = torch.tensor(
                    rewards, dtype=torch.float32, device=device
                )
                advantages = group_relative_advantages(
                    rewards_t, group_size=config.group_size
                )

                # Log-probs under policy (grad) and reference (no grad).
                policy_lp = token_log_probs(
                    policy, sample.sequences, sample.attention_mask
                )
                with torch.no_grad():
                    ref_lp = token_log_probs(
                        reference, sample.sequences, sample.attention_mask
                    )

                comp_mask = _align_completion_lp(policy_lp, sample.completion_mask)

                out = grpo_loss(
                    policy_token_lp=policy_lp,
                    ref_token_lp=ref_lp,
                    advantages=advantages,
                    completion_mask=comp_mask,
                    beta=config.beta,
                )
                # Average across prompts in the step.
                loss = out.loss / len(batch_items)
                loss.backward()
                step_loss_val += out.loss.item()
                step_kl_val += out.kl_loss.item()

            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

            mean_reward = sum(step_rewards) / max(1, len(step_rewards))
            record = {
                "step": step,
                "mean_reward": mean_reward,
                "loss": step_loss_val / len(batch_items),
                "kl": step_kl_val / len(batch_items),
            }
            logs.append(record)
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

    return logs
