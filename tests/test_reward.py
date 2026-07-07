"""Tests for the weighted reward function."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reward import (
    RewardWeights,
    compute_reward,
    extract_answer,
)

GOLD = 42.0

# Four archetypal completions.
CORRECT_FORMATTED = "Adding them up, the total is \\boxed{42}."
CORRECT_UNFORMATTED = "If we add these, we get 42 in the end."
WRONG_FORMATTED = "The total comes to \\boxed{7}."
WRONG_UNFORMATTED = "I think the answer is around 7 somewhere."
MALFORMED = "The answer is somewhere but I cannot say exactly."


def test_extract_boxed():
    val, fmt = extract_answer(CORRECT_FORMATTED)
    assert val == 42.0
    assert fmt is True


def test_extract_hash_format():
    val, fmt = extract_answer("Reasoning here.\n#### 42")
    assert val == 42.0
    assert fmt is True


def test_extract_fallback_last_number_not_formatted():
    val, fmt = extract_answer(CORRECT_UNFORMATTED)
    assert val == 42.0
    assert fmt is False


def test_extract_malformed_returns_none():
    val, fmt = extract_answer(MALFORMED)
    assert val is None
    assert fmt is False


def test_default_ranking_order():
    w = RewardWeights()  # correct=1.0, format=0.5, malformed=0.5
    cf = compute_reward(CORRECT_FORMATTED, GOLD, w).total
    cu = compute_reward(CORRECT_UNFORMATTED, GOLD, w).total
    wf = compute_reward(WRONG_FORMATTED, GOLD, w).total
    wu = compute_reward(WRONG_UNFORMATTED, GOLD, w).total
    mm = compute_reward(MALFORMED, GOLD, w).total

    # correct+formatted is strictly the best; malformed strictly the worst.
    assert cf > cu > wf > wu > mm


def test_correct_formatted_scores_highest():
    w = RewardWeights()
    scores = {
        "cf": compute_reward(CORRECT_FORMATTED, GOLD, w).total,
        "cu": compute_reward(CORRECT_UNFORMATTED, GOLD, w).total,
        "wf": compute_reward(WRONG_FORMATTED, GOLD, w).total,
        "mm": compute_reward(MALFORMED, GOLD, w).total,
    }
    assert max(scores, key=scores.get) == "cf"


def test_malformed_scores_lowest():
    w = RewardWeights()
    scores = {
        "cf": compute_reward(CORRECT_FORMATTED, GOLD, w).total,
        "wf": compute_reward(WRONG_FORMATTED, GOLD, w).total,
        "wu": compute_reward(WRONG_UNFORMATTED, GOLD, w).total,
        "mm": compute_reward(MALFORMED, GOLD, w).total,
    }
    assert min(scores, key=scores.get) == "mm"


def test_weights_change_ordering():
    # With a large format weight, a well-formatted WRONG answer can beat an
    # unformatted CORRECT answer, flipping the default ranking.
    heavy_format = RewardWeights(w_correct=1.0, w_format=2.0, w_malformed=0.5)
    cu = compute_reward(CORRECT_UNFORMATTED, GOLD, heavy_format).total
    wf = compute_reward(WRONG_FORMATTED, GOLD, heavy_format).total
    assert wf > cu

    # Under default weights the ordering is the opposite.
    default = RewardWeights()
    cu_d = compute_reward(CORRECT_UNFORMATTED, GOLD, default).total
    wf_d = compute_reward(WRONG_FORMATTED, GOLD, default).total
    assert cu_d > wf_d


def test_malformed_penalty_weight_effect():
    # Zero malformed penalty raises the malformed score up to the wrong-answer
    # baseline (both 0 total), removing the strict gap.
    no_penalty = RewardWeights(w_correct=1.0, w_format=0.5, w_malformed=0.0)
    mm = compute_reward(MALFORMED, GOLD, no_penalty).total
    wu = compute_reward(WRONG_UNFORMATTED, GOLD, no_penalty).total
    assert mm == wu == 0.0


def test_breakdown_components():
    w = RewardWeights()
    b = compute_reward(CORRECT_FORMATTED, GOLD, w)
    assert b.correctness == 1.0
    assert b.format_present == 1.0
    assert b.malformed == 0.0
    assert b.total == 1.0 * 1.0 + 0.5 * 1.0 - 0.5 * 0.0
