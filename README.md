# grpo-finetune-walkthrough

Fine-tune a small instruct model with GRPO (Group Relative Policy Optimization)
on a verifiable arithmetic task, using a from-scratch implementation of the
group-relative advantage and policy-gradient loss (no TRL for the core math).

## Problem

Reinforcement learning from verifiable rewards is a clean setting: for math
with known answers you can score a completion exactly ("is the number right,
and is it in the required format?"). The non-trivial part is the RL update.
PPO needs a separately trained value network as a baseline, which is fiddly and
memory-heavy. GRPO removes the critic: it samples a *group* of completions per
prompt and uses the group's own reward statistics as the baseline. This repo
implements that group-relative advantage and the resulting policy-gradient plus
KL loss directly in PyTorch, so the math is visible rather than hidden inside a
library.

## Approach

- Sample a group of G completions per prompt from the current policy.
- Score each completion with a custom weighted reward:
  `w_correct * correctness + w_format * format_present - w_malformed * malformed`.
  Correctness dominates; the format term teaches the model to emit an answer
  inside `\boxed{}`; the malformed penalty pushes non-answers strictly below
  wrong-but-parseable ones.
- Compute the group-relative advantage `A_i = (r_i - mean(r)) / (std(r) + eps)`.
  A group with no reward spread contributes no gradient.
- Update with a REINFORCE-style surrogate `L_pg = -mean(A_i * log pi(token))`
  over generated tokens, plus a KL penalty `beta * KL(pi || pi_ref)` to a
  frozen reference copy, using Schulman's low-variance unbiased KL estimator.
- Log mean reward per step (the reward curve) and measure exact-match eval
  accuracy before and after training.

### The GRPO advantage math

For a prompt, sample completions with rewards `r_1..r_G`. The advantage for
completion i is

```
A_i = (r_i - mean(r_1..r_G)) / (std(r_1..r_G) + eps)
```

Mean subtraction gives the baseline (no critic needed); std division
normalizes the update scale within the group. Each generated token in
completion i shares the scalar `A_i`. Tokens in above-average completions get
their probability pushed up; below-average ones get pushed down. If all rewards
in a group are equal, every `A_i` is 0 and there is nothing to learn from that
group. See the module docstring in `src/grpo.py` for the full derivation.

## Setup

```bash
# create an environment (either tool)
uv venv --python 3.12 .venv        # or: python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

# install torch from the CUDA 12.8 index (RTX 5090 / sm_120), then the rest
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

cp .env.example .env                # HF_TOKEN is optional (Qwen is public)
```

## How to run

```bash
# 1. generate the verifiable math dataset (train/eval split)
python scripts/00_make_data.py --n 400 --eval-frac 0.2

# 2. eval BEFORE training (baseline accuracy on the eval split)
python scripts/02_eval.py --model Qwen/Qwen2.5-0.5B-Instruct --label before

# 3. train with GRPO; writes outputs/reward_log.jsonl and outputs/reward_curve.png
python scripts/01_train.py --steps 60 --group-size 8 --prompts-per-step 4

# 4. eval AFTER training (point --model at the saved checkpoint)
python scripts/02_eval.py --model checkpoints/grpo --label after
```

Run the tests (these use tiny fake tensors and do not download the model):

```bash
pytest -q
```

Useful training flags: `--model` (swap the base model), `--beta` (KL weight),
`--w-correct/--w-format/--w-malformed` (reward weights), `--lr`, `--steps`.

## Results

The numbers below come from a minimal-scale demo run on a single RTX 5090 with
`Qwen/Qwen2.5-0.5B-Instruct` as the base model, trained from scratch with the
GRPO code in this repo: 20 steps, group size 4, 2 prompts per step,
`max_new_tokens` 64, on the verifiable arithmetic task, evaluated on 80 held-out
items.

| Metric                           | Value        |
| -------------------------------- | ------------ |
| Eval exact-match accuracy before | 0.000 (0/80) |
| Eval exact-match accuracy after  | 0.013 (1/80) |
| Formatted-answer rate before     | 0/80         |
| Formatted-answer rate after      | 0/80         |
| Mean reward, step 0              | 0.125        |
| Mean reward, step 19             | 0.250        |
| pytest                           | 17 passed    |

![Reward curve over 20 GRPO steps](docs/reward_curve.png)

**Reward curve** (`docs/reward_curve.png`, also written to
`outputs/reward_curve.png`): the mean reward per step roughly doubles across the
run, from 0.125 at step 0 to 0.250 at step 19, with the expected step-to-step
noise because each step samples a fresh small batch of prompts.

### Read this before drawing conclusions

This is a tiny 20-step demonstration run, not a converged model. Its only job is
to show that the from-scratch GRPO machinery works end to end and produces a
rising reward signal (0.125 to 0.25). At this scale the eval accuracy barely
moves (0/80 to 1/80) and format compliance has not emerged yet (0/80 answers
land inside `\boxed{}` both before and after). Real accuracy and format gains
need far more steps, many more prompts per step, and longer generations than
this minimal RTX 5090 demo uses. Treat these numbers as a correctness check on
the training loop, not as a measure of how well GRPO can do on this task.

## What I'd do next at larger scale

Add a PPO-style clipped importance ratio with multiple inner epochs per batch
of samples (letting the sampling and update policies diverge for better sample
efficiency), and move generation to a batched or vLLM-backed sampler so groups
across many prompts are produced in parallel. I would also scale to real GSM8K
with a stronger base model and track KL and reward-component curves separately
to tune the correctness/format/penalty weights.
