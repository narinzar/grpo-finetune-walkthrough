"""Exact-match evaluation on the eval split.

Accuracy is the fraction of eval items whose parsed numeric answer equals the
ground truth. Uses greedy decoding for a deterministic before/after comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tqdm import tqdm

from .data import MathItem, build_prompt
from .model import format_chat_prompt
from .reward import extract_answer


@dataclass
class EvalResult:
    accuracy: float
    n: int
    n_correct: int
    n_formatted: int


def _match(pred, gold, tol: float = 1e-4) -> bool:
    return pred is not None and abs(pred - gold) <= tol


@torch.no_grad()
def evaluate(
    tokenizer,
    model,
    eval_items: list[MathItem],
    device: str,
    max_new_tokens: int = 200,
) -> EvalResult:
    """Greedy-decode each eval prompt and compute exact-match accuracy."""
    model.eval()
    n_correct = 0
    n_formatted = 0

    for item in tqdm(eval_items, desc="eval"):
        user_prompt = build_prompt(item.prompt)
        prompt_text = format_chat_prompt(tokenizer, user_prompt)
        enc = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_len = enc["input_ids"].shape[1]

        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
        text = tokenizer.decode(
            out[0, prompt_len:], skip_special_tokens=True
        )
        pred, formatted = extract_answer(text)
        if _match(pred, item.answer):
            n_correct += 1
        if formatted:
            n_formatted += 1

    n = len(eval_items)
    return EvalResult(
        accuracy=n_correct / max(1, n),
        n=n,
        n_correct=n_correct,
        n_formatted=n_formatted,
    )
