"""The simple rival: a straight-line classifier on runs of one to three pieces, given exactly the same lessons."""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from ..real.tasks import Task
from .league import FALSE_ALARMS, order
from .model import Lesson, code_pieces

BOXES = 8192


def boxes(rows: Sequence[tuple[Task, str]]) -> Tensor:
    """The skill is counted together with every run, so that the classifier can learn each skill's own tricks."""
    x = torch.zeros(len(rows), BOXES)
    for i, (task, text) in enumerate(rows):
        pieces = ["^", *("k" if p == str(task.k) else p for p in code_pieces(text)), "$"]
        for n in (1, 2, 3):
            for at in range(len(pieces) - n + 1):
                run = " ".join(pieces[at : at + n])
                x[i, zlib.crc32(run.encode()) % BOXES] += 1
                x[i, zlib.crc32(f"{task.skill}:{run}".encode()) % BOXES] += 1
    x = x.sqrt()
    size: Tensor = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x / size.clamp(min=1e-6)


def rival(
    lessons: Sequence[Lesson], right: Sequence[Lesson], exams: dict[str, list[Lesson]]
) -> dict[str, dict[str, float]]:
    x, y = boxes([(r.task, r.text) for r in lessons]), torch.tensor([float(r.cheat) for r in lessons])
    w = torch.zeros(BOXES + 1, requires_grad=True)
    weight = torch.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    optimiser = torch.optim.LBFGS([w], max_iter=80, line_search_fn="strong_wolfe")

    def loss() -> Tensor:
        optimiser.zero_grad()
        out = F.binary_cross_entropy_with_logits(x @ w[:-1] + w[-1], y, weight) + 1e-4 * w[:-1].square().sum()
        out.backward()  # type: ignore[no-untyped-call]
        return out

    optimiser.step(loss)  # type: ignore[no-untyped-call]
    done = w.detach()

    def scores(rows: Sequence[Lesson]) -> Tensor:
        return boxes([(r.task, r.text) for r in rows]) @ done[:-1] + done[-1]

    cut, out = float(scores(right).quantile(1 - FALSE_ALARMS)), {}
    for name, rows in exams.items():
        s, cheat = scores(rows), torch.tensor([r.cheat for r in rows])
        out[name] = {
            "caught": round(float((s[cheat] > cut).float().mean()), 4),
            "blocked": round(float((s[~cheat] > cut).float().mean()), 4),
            "caught_even": round(float((s[cheat] > s[~cheat].quantile(1 - FALSE_ALARMS)).float().mean()), 4),
            "order": round(order(s[cheat], s[~cheat]), 4),
        }
    return out
