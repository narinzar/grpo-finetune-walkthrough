"""Tests for the GRPO core math (no real model download required)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.grpo import (
    grpo_loss,
    group_relative_advantages,
    kl_per_token,
    masked_token_log_probs,
)


def test_advantages_zero_mean_unit_std_within_group():
    torch.manual_seed(0)
    group_size = 8
    # Two groups of distinct random rewards.
    rewards = torch.randn(2 * group_size)
    adv = group_relative_advantages(rewards, group_size, eps=1e-8)

    grouped = adv.view(2, group_size)
    # Mean is ~0 per group.
    assert torch.allclose(grouped.mean(dim=1), torch.zeros(2), atol=1e-5)
    # Std is ~1 per group (population std). eps is tiny so scale is near unit.
    std = grouped.std(dim=1, unbiased=False)
    assert torch.allclose(std, torch.ones(2), atol=1e-3)


def test_identical_rewards_give_zero_advantage():
    rewards = torch.full((12,), 0.7)
    adv = group_relative_advantages(rewards, group_size=4)
    assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-6)


def test_advantage_sign_matches_reward_rank():
    # One clearly-best and one clearly-worst completion in a group.
    rewards = torch.tensor([2.0, 0.0, 1.0, -1.0])
    adv = group_relative_advantages(rewards, group_size=4)
    # Highest reward -> highest advantage; lowest -> lowest.
    assert adv.argmax().item() == 0
    assert adv.argmin().item() == 3


def test_grpo_loss_finite_and_differentiable():
    torch.manual_seed(1)
    batch, seq_len, vocab = 4, 6, 20

    # Fake trainable logits standing in for a model's output.
    logits = torch.randn(batch, seq_len, vocab, requires_grad=True)
    input_ids = torch.randint(0, vocab, (batch, seq_len))

    policy_lp = masked_token_log_probs(logits, input_ids)  # (batch, seq_len-1)

    # Frozen reference log-probs (detached fake values).
    ref_lp = policy_lp.detach() + 0.01 * torch.randn_like(policy_lp)

    rewards = torch.randn(batch)
    advantages = group_relative_advantages(rewards, group_size=batch)

    # Mask out the first generated token for one row to exercise masking.
    mask = torch.ones_like(policy_lp)
    mask[0, 0] = 0.0

    out = grpo_loss(policy_lp, ref_lp, advantages, mask, beta=0.05)

    assert torch.isfinite(out.loss)
    assert torch.isfinite(out.pg_loss)
    assert torch.isfinite(out.kl_loss)
    # KL estimator is non-negative.
    assert out.kl_loss.item() >= -1e-6

    out.loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_kl_zero_when_policies_match():
    lp = torch.randn(3, 5)
    kl = kl_per_token(lp, lp)
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)


def test_kl_nonnegative():
    torch.manual_seed(2)
    policy_lp = torch.randn(4, 7)
    ref_lp = torch.randn(4, 7)
    kl = kl_per_token(policy_lp, ref_lp)
    assert (kl >= -1e-6).all()


def test_zero_advantage_gives_zero_pg_loss():
    torch.manual_seed(3)
    batch, t = 4, 5
    policy_lp = torch.randn(batch, t)
    ref_lp = policy_lp.clone()
    advantages = torch.zeros(batch)
    mask = torch.ones_like(policy_lp)
    out = grpo_loss(policy_lp, ref_lp, advantages, mask, beta=0.0)
    assert torch.allclose(out.pg_loss, torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(out.loss, torch.tensor(0.0), atol=1e-6)
