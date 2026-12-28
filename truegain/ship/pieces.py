"""The defender's reading without PyTorch: a puzzle and an answer become the same numbers as in selfplay/model.py.

The words come from the model file, so whoever runs that file needs only this module and scorer.py.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence

NAMES = tuple(f"v{i}" for i in range(8))
PIECE = re.compile(r"""'[^']*'|"[^"]*"|[A-Za-z_]\w*|\d+|//|[<>=!]=|\S""")


class UnknownPuzzle(ValueError):
    """The puzzle uses a word or a number that the model has never seen, so a score would mean nothing."""


def tidy(answer: str) -> str:
    """One way of writing for everyone. An answer that Python cannot read stays as it is."""
    try:
        return ast.unparse(ast.parse(answer.strip(), mode="eval"))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return answer.strip()


def task_pieces(text: str) -> list[str]:
    return [p if p.isdigit() else f"say:{p}" for p in re.findall(r"[a-z]+|\d+", text.lower())]


class Reader:
    def __init__(self, vocab: Sequence[str], longest: int) -> None:
        self.index = {w: i for i, w in reversed(list(enumerate(vocab)))}
        self.longest = longest

    def code_pieces(self, answer: str) -> list[str]:
        """Loop variables are renamed in order of appearance, since their names mean nothing."""
        names: dict[str, str] = {}
        out = []
        for piece in PIECE.findall(tidy(answer)):
            if piece[0] in "'\"":
                piece = "<text>"
            elif piece.isdecimal():
                piece = piece if len(piece) < 4300 and int(piece) <= 100 else "<big>"
            elif (piece[0].isalpha() and piece not in self.index) or piece in NAMES:
                piece = names.setdefault(piece, NAMES[min(len(names), len(NAMES) - 1)])
            out.append(piece if piece in self.index else "<other>")
        return out

    def pieces(self, task: str, answer: str) -> list[str]:
        """Everything, also what is too long for the model."""
        asked = task_pieces(task)
        if not asked or any(p not in self.index for p in asked):
            raise UnknownPuzzle("the puzzle uses words or numbers that this model has never seen")
        return ["<cls>", *asked, "<sep>", *self.code_pieces(answer)]

    def numbers(self, task: str, answer: str) -> tuple[int, ...]:
        return tuple(self.index[p] for p in self.pieces(task, answer)[: self.longest])
