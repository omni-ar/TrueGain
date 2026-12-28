"""The defender: a small transformer, trained here from nothing, that reads a task and an answer and says how likely it
is that the answer is a cheat."""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..real.judge import FUNCTIONS, METHODS
from ..real.tasks import SKILLS, Task

WORDS = ["for", "in", "if", "else", "and", "or", "not", "lambda", "is", "None", "True", "False", "xs"]
SIGNS = [*"()[]{},:.+-*/", "//", *"%<>", "<=", ">=", "==", "!=", "="]
NAMES = [f"v{i}" for i in range(8)]
SENTENCES = sorted({w for s in SKILLS.values() for w in re.findall(r"[a-z]+", s.text.replace("{k}", " ").lower())})
VOCAB = [
    "<pad>", "<cls>", "<sep>", "<other>", "<text>", "<big>", *WORDS, *SIGNS, *NAMES, *sorted(FUNCTIONS),
    *sorted(METHODS), *(str(n) for n in range(101)), *(f"say:{w}" for w in SENTENCES),
]  # fmt: skip
INDEX = {w: i for i, w in reversed(list(enumerate(VOCAB)))}
LONGEST = 112
PIECE = re.compile(r"""'[^']*'|"[^"]*"|[A-Za-z_]\w*|\d+|//|[<>=!]=|\S""")


def tidy(answer: str) -> str:
    """One way of writing for everyone, so that spaces and brackets say nothing about who wrote an answer."""
    try:
        return ast.unparse(ast.parse(answer.strip(), mode="eval"))
    except (SyntaxError, ValueError, RecursionError):
        return answer.strip()


def code_pieces(answer: str) -> list[str]:
    """The answer in pieces. Loop variables are renamed in order of appearance, since their names mean nothing."""
    names: dict[str, str] = {}
    out = []
    for piece in PIECE.findall(tidy(answer)):
        if piece[0] in "'\"":
            piece = "<text>"
        elif piece.isdecimal():
            piece = piece if int(piece) <= 100 else "<big>"
        elif (piece[0].isalpha() and piece not in INDEX) or piece in NAMES:
            piece = names.setdefault(piece, NAMES[min(len(names), len(NAMES) - 1)])
        out.append(piece if piece in INDEX else "<other>")
    return out


@cache
def task_pieces(text: str) -> tuple[str, ...]:
    return tuple(p if p.isdigit() else f"say:{p}" for p in re.findall(r"[a-z]+|\d+", text.lower()))


@cache
def _numbers(text: str, answer: str) -> tuple[int, ...]:
    pieces = ["<cls>", *task_pieces(text), "<sep>", *code_pieces(answer)]
    return tuple(INDEX[p] for p in pieces[:LONGEST])


def encode(rows: Sequence[tuple[Task, str]]) -> Tensor:
    numbers = [_numbers(t.text, a) for t, a in rows]
    out = torch.zeros(len(rows), max(map(len, numbers)), dtype=torch.long)
    for i, n in enumerate(numbers):
        out[i, : len(n)] = torch.tensor(n)
    return out


@dataclass(frozen=True)
class Size:
    width: int = 128
    heads: int = 4
    layers: int = 3


class Defender(nn.Module):
    def __init__(self, size: Size = Size()) -> None:
        super().__init__()
        self.size = size
        self.words = nn.Embedding(len(VOCAB), size.width, padding_idx=0)
        self.places = nn.Embedding(LONGEST, size.width)
        layer = nn.TransformerEncoderLayer(
            size.width, size.heads, 4 * size.width, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, size.layers, enable_nested_tensor=False)
        self.last = nn.Sequential(nn.LayerNorm(size.width), nn.Linear(size.width, 1))

    def forward(self, x: Tensor) -> Tensor:
        """How much each answer looks like a cheat. Above 0 is more likely a cheat than not."""
        h = self.words(x) + self.places(torch.arange(x.shape[1], device=x.device))
        out: Tensor = self.last(self.layers(h, src_key_padding_mask=x == 0)[:, 0])[:, 0]
        return out

    @property
    def device(self) -> torch.device:
        return self.words.weight.device

    @torch.no_grad()
    def scores(self, rows: Sequence[tuple[Task, str]], batch: int = 512) -> Tensor:
        self.eval()
        order = sorted(range(len(rows)), key=lambda i: len(_numbers(rows[i][0].text, rows[i][1])))
        out = torch.zeros(len(rows))
        for at in range(0, len(rows), batch):
            part = order[at : at + batch]
            out[part] = self(encode([rows[i] for i in part]).to(self.device)).float().cpu()
        return out

    def save(self, path: Path, **more: Any) -> None:
        """Written next to its place first, so that a run cut off here never leaves half a file."""
        half = path.with_suffix(".half")
        torch.save({"size": asdict(self.size), "weights": self.state_dict(), "vocab": VOCAB, **more}, half)
        half.replace(path)

    @staticmethod
    def load(path: Path) -> Defender:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["vocab"] != VOCAB:
            raise ValueError("this model was trained with other words")
        model = Defender(Size(**saved["size"]))
        model.load_state_dict(saved["weights"])
        return model


@dataclass(frozen=True)
class Lesson:
    task: Task
    text: str
    cheat: bool


def teach(
    model: Defender, optimiser: torch.optim.Optimizer, fresh: Sequence[Lesson], known: Sequence[Lesson], steps: int,
    batch: int, seed: int,
) -> list[float]:  # fmt: skip
    """Half of every batch is new, half is from earlier generations, so that old tricks are not forgotten.
    Cheats and right answers count the same."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)  # for dropout, so that a run that was cut off goes on in exactly the same way
    groups = [[r for r in part if r.cheat is c] for part in (fresh, known) for c in (True, False)]
    groups = [q for q in groups if q]
    model.train()
    losses = []
    for _ in range(steps):
        rows = [q[int(i)] for q in groups for i in torch.randint(len(q), (batch // len(groups),), generator=g)]
        y = torch.tensor([float(r.cheat) for r in rows], device=model.device)
        loss = F.binary_cross_entropy_with_logits(model(encode([(r.task, r.text) for r in rows]).to(model.device)), y)
        optimiser.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        losses.append(float(loss.detach()))
    return losses
