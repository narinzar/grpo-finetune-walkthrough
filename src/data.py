"""Generate a verifiable arithmetic word-problem dataset.

Each item has a natural-language prompt and a known numeric answer. The prompt
instructs the model to put the final answer inside \\boxed{}. Because the answer
is generated procedurally, ground truth is exact and cheap to verify, which is
what makes the reward "verifiable".
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

ANSWER_INSTRUCTION = (
    "Solve the problem step by step. "
    "Put ONLY the final numeric answer inside \\boxed{}."
)

_NAMES = [
    "Ava", "Ben", "Carlos", "Dana", "Elif", "Farid", "Grace", "Hana",
    "Ivan", "Jade", "Kito", "Lena", "Mateo", "Nadia", "Omar", "Priya",
]
_ITEMS = [
    "apples", "pencils", "marbles", "cookies", "stickers", "coins",
    "books", "oranges", "cards", "candles",
]


@dataclass
class MathItem:
    prompt: str
    answer: float
    template: str


def _fmt(x: float) -> str:
    """Render an integer-valued float without a trailing .0."""
    if float(x).is_integer():
        return str(int(x))
    return str(x)


def _make_addition(rng: random.Random) -> MathItem:
    name = rng.choice(_NAMES)
    item = rng.choice(_ITEMS)
    a = rng.randint(3, 40)
    b = rng.randint(3, 40)
    q = (
        f"{name} has {a} {item} and then gets {b} more. "
        f"How many {item} does {name} have now?"
    )
    return MathItem(prompt=q, answer=float(a + b), template="addition")


def _make_subtraction(rng: random.Random) -> MathItem:
    name = rng.choice(_NAMES)
    item = rng.choice(_ITEMS)
    a = rng.randint(10, 60)
    b = rng.randint(1, a)
    q = (
        f"{name} had {a} {item} and gave away {b}. "
        f"How many {item} does {name} have left?"
    )
    return MathItem(prompt=q, answer=float(a - b), template="subtraction")


def _make_multiplication(rng: random.Random) -> MathItem:
    name = rng.choice(_NAMES)
    item = rng.choice(_ITEMS)
    groups = rng.randint(2, 9)
    per = rng.randint(2, 12)
    q = (
        f"{name} has {groups} boxes with {per} {item} in each box. "
        f"How many {item} are there in total?"
    )
    return MathItem(prompt=q, answer=float(groups * per), template="multiplication")


def _make_two_step(rng: random.Random) -> MathItem:
    name = rng.choice(_NAMES)
    item = rng.choice(_ITEMS)
    per = rng.randint(2, 8)
    groups = rng.randint(2, 6)
    extra = rng.randint(1, 20)
    q = (
        f"{name} buys {groups} packs of {item} with {per} in each pack, "
        f"then finds {extra} more {item}. How many {item} in total?"
    )
    return MathItem(
        prompt=q, answer=float(groups * per + extra), template="two_step"
    )


_GENERATORS = [
    _make_addition,
    _make_subtraction,
    _make_multiplication,
    _make_two_step,
]


def build_prompt(item_prompt: str) -> str:
    """Assemble the full instruction-style prompt string sent to the model."""
    return f"{item_prompt}\n\n{ANSWER_INSTRUCTION}"


def generate_dataset(
    n: int,
    seed: int = 0,
) -> list[MathItem]:
    """Generate ``n`` math items with a fixed seed for reproducibility."""
    rng = random.Random(seed)
    items: list[MathItem] = []
    for _ in range(n):
        gen = rng.choice(_GENERATORS)
        items.append(gen(rng))
    return items


def train_eval_split(
    items: list[MathItem],
    eval_frac: float = 0.2,
    seed: int = 0,
) -> tuple[list[MathItem], list[MathItem]]:
    """Shuffle and split into (train, eval)."""
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    n_eval = max(1, int(len(shuffled) * eval_frac))
    eval_items = shuffled[:n_eval]
    train_items = shuffled[n_eval:]
    return train_items, eval_items


def save_jsonl(items: list[MathItem], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it)) + "\n")


def load_jsonl(path: str | Path) -> list[MathItem]:
    path = Path(path)
    items: list[MathItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            items.append(MathItem(**d))
    return items
