# outputs/

Training artifacts land here. Nothing is committed except this file.

After running `python scripts/01_train.py`:

- `reward_log.jsonl` - per-step log with `step`, `mean_reward`, `loss`, `kl`.
- `reward_curve.png`  - mean reward per GRPO step (the reward curve).

The mean reward should trend upward as the policy learns to produce correct,
well-formatted answers.
