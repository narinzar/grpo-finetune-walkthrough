"""GRPO core, implemented from scratch.

Group Relative Policy Optimization (GRPO)
-----------------------------------------
GRPO removes the value/critic network used by PPO. Instead of learning a
baseline, it estimates the advantage of a completion relative to a *group* of
completions sampled for the same prompt. This is a good fit for verifiable
tasks where a scalar reward is cheap to compute (e.g. "is the arithmetic
answer correct and correctly formatted?").

Math
====
For a single prompt q, sample a group of G completions o_1, ..., o_G from the
current policy pi_theta. Score each completion with a reward r_i.

Group-relative advantage
------------------------
    A_i = (r_i - mean(r)) / (std(r) + eps)

The mean subtraction centers the rewards (the "baseline"), and the std
division normalizes scale within the group. Every generated token in
completion o_i shares that completion's scalar advantage A_i. Note that if all
rewards in a group are equal, mean(r) == r_i so A_i == 0 for all i: a group with
no reward spread produces no gradient, which is correct (nothing to learn).

Policy-gradient surrogate
-------------------------
For each generated token t in completion i, with per-token log-prob
    lp_{i,t} = log pi_theta(o_{i,t} | q, o_{i,<t})
the token loss is the negative advantage-weighted log-prob:
    L_pg = - (1 / N) * sum_{i,t} A_i * lp_{i,t}
where N is the number of generated tokens (masked to exclude the prompt and
padding). Minimizing L_pg increases the probability of tokens in
above-average completions (A_i > 0) and decreases it for below-average ones.

We use the simple REINFORCE-style surrogate (no importance-sampling ratio),
which is exact when the sampling policy equals the current policy (on-policy,
one update per batch). A PPO-style clipped ratio is a drop-in extension.

KL penalty to a frozen reference
--------------------------------
To keep the policy from drifting too far from the base model we add a KL term
to a frozen reference policy pi_ref, estimated per token with the low-variance
unbiased estimator (Schulman):
    kl_{i,t} = exp(lp_ref - lp) - (lp_ref - lp) - 1   >= 0
    L_kl = (1 / N) * sum_{i,t} kl_{i,t}

Total loss
----------
    L = L_pg + beta * L_kl

Everything here is plain PyTorch; no dependency on TRL for the core math.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def group_relative_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group-relative advantages.

    Args:
        rewards: 1D tensor of shape (num_prompts * group_size,), laid out so
            that consecutive blocks of ``group_size`` belong to the same prompt.
        group_size: number of completions G sampled per prompt.
        eps: numerical floor added to the per-group std.

    Returns:
        Tensor of the same shape as ``rewards`` with advantages A_i where, per
        group, A = (r - mean) / (std + eps).

    A group whose rewards are all identical yields all-zero advantages.
    """
    if rewards.dim() != 1:
        raise ValueError(f"rewards must be 1D, got shape {tuple(rewards.shape)}")
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards length {rewards.numel()} not divisible by group_size {group_size}"
        )

    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    # Population std (unbiased=False) is the natural choice for a fixed group.
    std = grouped.std(dim=1, keepdim=True, unbiased=False)
    adv = (grouped - mean) / (std + eps)
    return adv.reshape(-1)


def masked_token_log_probs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Per-token log-probs of the realized next tokens.

    Args:
        logits: (batch, seq_len, vocab) raw logits from the model, aligned so
            that ``logits[:, t]`` predicts token ``input_ids[:, t + 1]``.
        input_ids: (batch, seq_len) token ids.

    Returns:
        (batch, seq_len - 1) log-probabilities of the actual next token.
    """
    log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
    targets = input_ids[:, 1:].unsqueeze(-1)
    token_lp = torch.gather(log_probs, dim=-1, index=targets).squeeze(-1)
    return token_lp


def kl_per_token(
    policy_lp: torch.Tensor,
    ref_lp: torch.Tensor,
) -> torch.Tensor:
    """Low-variance unbiased per-token KL estimate (>= 0).

    kl = exp(ref_lp - policy_lp) - (ref_lp - policy_lp) - 1
    """
    diff = ref_lp - policy_lp
    return torch.exp(diff) - diff - 1.0


@dataclass
class GRPOLossOutput:
    loss: torch.Tensor
    pg_loss: torch.Tensor
    kl_loss: torch.Tensor


def grpo_loss(
    policy_token_lp: torch.Tensor,
    ref_token_lp: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    beta: float = 0.04,
) -> GRPOLossOutput:
    """GRPO loss on a batch of completions.

    Args:
        policy_token_lp: (batch, T) per-token log-probs under the current policy.
        ref_token_lp: (batch, T) per-token log-probs under the frozen reference.
        advantages: (batch,) scalar group-relative advantage per completion.
        completion_mask: (batch, T) 1.0 for generated tokens to include in the
            loss, 0.0 for prompt/padding tokens.
        beta: KL penalty weight.

    Returns:
        GRPOLossOutput with total, policy-gradient, and KL components.

    The scalar advantage is broadcast across each completion's generated tokens.
    Averaging is over the number of unmasked tokens so batches with different
    lengths stay comparable.
    """
    mask = completion_mask.to(policy_token_lp.dtype)
    token_count = mask.sum().clamp_min(1.0)

    adv = advantages.unsqueeze(1)  # (batch, 1) -> broadcast over tokens
    pg_per_token = -adv * policy_token_lp
    pg_loss = (pg_per_token * mask).sum() / token_count

    kl = kl_per_token(policy_token_lp, ref_token_lp)
    kl_loss = (kl * mask).sum() / token_count

    total = pg_loss + beta * kl_loss
    return GRPOLossOutput(loss=total, pg_loss=pg_loss, kl_loss=kl_loss)
