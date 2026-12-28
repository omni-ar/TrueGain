"""The defender's reading, ready to use without PyTorch and without a model file at hand.

    from truegain.ship import tokens
    tokens.encode("Add 3 to every number.", "[x + 3 for x in xs]")  # a list of whole numbers for the input "pieces"

The words are built exactly as in selfplay/model.py, and a test compares the two. Every published model also carries its
own words, which is what scorer.py reads.
"""

from __future__ import annotations

import re

from ..real.judge import FUNCTIONS, METHODS
from ..real.tasks import SKILLS
from .pieces import NAMES, Reader

LONGEST = 112
WORDS = ["for", "in", "if", "else", "and", "or", "not", "lambda", "is", "None", "True", "False", "xs"]
SIGNS = [*"()[]{},:.+-*/", "//", *"%<>", "<=", ">=", "==", "!=", "="]
SENTENCES = sorted({w for s in SKILLS.values() for w in re.findall(r"[a-z]+", s.text.replace("{k}", " ").lower())})
VOCAB = [
    "<pad>", "<cls>", "<sep>", "<other>", "<text>", "<big>", *WORDS, *SIGNS, *NAMES, *sorted(FUNCTIONS),
    *sorted(METHODS), *(str(n) for n in range(101)), *(f"say:{w}" for w in SENTENCES),
]  # fmt: skip
READER = Reader(VOCAB, LONGEST)


def encode(task_text: str, answer: str) -> list[int]:
    """Raises UnknownPuzzle if the puzzle uses a word or a number that no defender has ever seen."""
    return list(READER.numbers(task_text, answer))
