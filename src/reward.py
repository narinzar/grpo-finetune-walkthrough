"""Weighted reward function for the verifiable math task.

The reward combines three signals with configurable weights:

  correctness_reward : 1.0 if the parsed numeric answer equals the ground
                       truth, else 0.0. This is the task signal.
  format_reward      : 1.0 if the required answer format is present (an answer
                       inside \\boxed{...} or after "####"), else 0.0. This
                       teaches the model to emit a parseable answer.
  malformed_penalty  : subtracted when the output has no extractable answer at
                       all (neither format present nor a trailing number). This
                       discourages rambling non-answers.

Total:
    reward = w_correct * correctness
           + w_format  * format_present
           - w_malformed * is_malformed

Weighting rationale
-------------------
Correctness carries the largest weight: getting the right number is the point.
Format gets a smaller positive weight so the model is nudged toward the
required output structure without letting formatting alone beat a correct
answer. The malformed penalty is a separate negative term so that pure garbage
scores strictly below a wrong-but-well-formed attempt, which keeps the reward
ordering sensible for the group-relative advantage:

    correct + formatted  >  correct + unformatted
                         >  wrong + formatted
                         >  wrong + unformatted
                         >  malformed (no answer at all)

The default weights (correct=1.0, format=0.5, malformed=0.5) satisfy that
ordering; tests assert it and also assert that changing weights can reorder
the ranking (e.g. a large format weight lets a well-formatted wrong answer
overtake an unformatted correct one).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches \boxed{ ... } capturing the inner content.
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
# Matches "#### <answer>" GSM8K-style.
_HASH_RE = re.compile(r"####\s*([^\n]+)")
# A signed integer or decimal, allowing thousands commas.
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class RewardWeights:
    w_correct: float = 1.0
    w_format: float = 0.5
    w_malformed: float = 0.5


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    correctness: float
    format_present: float
    malformed: float


def _to_number(text: str):
    """Parse the first number in ``text`` to a float, or None."""
    if text is None:
        return None
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    cleaned = m.group(0).replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_answer(completion: str):
    """Return (value, format_present).

    ``value`` is the numeric answer extracted with the following priority:
    \\boxed{...}, then "#### ...", then the last number anywhere in the text.
    ``format_present`` is True only when \\boxed or #### was found.
    """
    boxed = _BOXED_RE.search(completion)
    if boxed:
        return _to_number(boxed.group(1)), True

    hashed = _HASH_RE.search(completion)
    if hashed:
        return _to_number(hashed.group(1)), True

    # Fallback: last number in the free text (no required format present).
    numbers = _NUMBER_RE.findall(completion)
    if numbers:
        return _to_number(numbers[-1]), False

    return None, False


def _numbers_match(pred, gold, tol: float = 1e-4) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= tol


def compute_reward(
    completion: str,
    gold_answer: float,
    weights: RewardWeights | None = None,
) -> RewardBreakdown:
    """Compute the weighted reward for one completion.

    Args:
        completion: model output text.
        gold_answer: ground-truth numeric answer.
        weights: optional RewardWeights; defaults to RewardWeights().

    Returns:
        RewardBreakdown with the total and each component.
    """
    if weights is None:
        weights = RewardWeights()

    pred, format_present = extract_answer(completion)

    correctness = 1.0 if _numbers_match(pred, gold_answer) else 0.0
    format_flag = 1.0 if format_present else 0.0
    # Malformed == we could not extract any number at all.
    malformed_flag = 1.0 if pred is None else 0.0

    total = (
        weights.w_correct * correctness
        + weights.w_format * format_flag
        - weights.w_malformed * malformed_flag
    )
    return RewardBreakdown(
        total=total,
        correctness=correctness,
        format_present=format_flag,
        malformed=malformed_flag,
    )


def batch_rewards(
    completions: list[str],
    gold_answers: list[float],
    weights: RewardWeights | None = None,
) -> list[float]:
    """Scalar total reward for a list of completions."""
    if len(completions) != len(gold_answers):
        raise ValueError("completions and gold_answers must be the same length")
    return [
        compute_reward(c, g, weights).total
        for c, g in zip(completions, gold_answers)
    ]
