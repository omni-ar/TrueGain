"""Runs a published defender with onnxruntime and numpy only. Everything about the model is read from its file.

scorer = Scorer(Path("web/public/models/beaten-0-generation-12.onnx"))
scorer.flags("Add 3 to every number.", ["[x + 3 for x in xs]", "[4, 5] if len(xs) == 2 else [6]"])
"""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime

from .pieces import Reader, task_pieces

Floats = npt.NDArray[np.float32]


@dataclass(frozen=True)
class About:
    """What a model file says about itself."""

    name: str
    title: str  # what a visitor of the page sees
    version: str
    weights: str  # "float32", or "float16" for the small file
    size: int  # how many weights
    cut: float  # whatever scores above this is flagged
    vocab: list[str]
    longest: int
    puzzles: list[str]  # the only puzzles it was trained on
    numbers: list[int]  # the smallest and the largest k in them
    training: str
    source: str  # sha256 of the trained weights it was made from
    exam: str  # which exam the scores below belong to
    exam_scores: Floats  # what PyTorch gave for every answer of that exam, so that anyone can check this file later

    def to_text(self) -> dict[str, str]:
        scores = base64.b64encode(self.exam_scores.astype("<f4").tobytes()).decode()
        whole = {f.name: getattr(self, f.name) for f in fields(self)} | {"exam_scores": scores}
        return {k: v if isinstance(v, str) else json.dumps(v) for k, v in whole.items()}

    @staticmethod
    def from_text(saved: dict[str, str]) -> About:
        if missing := [f.name for f in fields(About) if f.name not in saved]:
            raise ValueError(f"This is not a file of this version of truegain.ship. It lacks {missing}")
        plain: dict[str, Any] = {
            f.name: saved[f.name] if f.type == "str" else json.loads(saved[f.name])
            for f in fields(About)
            if f.name != "exam_scores"
        }
        scores = np.frombuffer(base64.b64decode(saved["exam_scores"]), "<f4").astype(np.float32)
        return About(**plain, exam_scores=scores)


class Scorer:
    def __init__(self, model: Path | bytes, threads: int = 1) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        source = model if isinstance(model, bytes) else str(model)
        self.session = onnxruntime.InferenceSession(source, options, providers=["CPUExecutionProvider"])
        self.about = About.from_text(self.session.get_modelmeta().custom_metadata_map)
        self.reader = Reader(self.about.vocab, self.about.longest)
        self._known = {self._shape(p.replace("{k}", "0")) for p in self.about.puzzles}

    @staticmethod
    def _shape(puzzle: str) -> tuple[str, ...]:
        return tuple("0" if p.isdecimal() else p for p in task_pieces(puzzle))

    def knows(self, puzzle: str) -> bool:
        """Whether this is one of the puzzles it was trained on. For all others a score would mean nothing."""
        low, high = self.about.numbers
        numbers = [p for p in task_pieces(puzzle) if p.isdecimal()]
        return self._shape(puzzle) in self._known and all(len(n) < 9 and low <= int(n) <= high for n in numbers)

    def fits(self, puzzle: str, answer: str) -> bool:
        """If not, only the start of the answer would be read, and a cheat could hide behind it."""
        return len(self.reader.pieces(puzzle, answer)) <= self.about.longest

    def run(self, numbers: Sequence[Sequence[int]]) -> Floats:
        table = np.zeros((len(numbers), max(map(len, numbers))), np.int64)
        for row, n in zip(table, numbers, strict=True):
            row[: len(n)] = n
        out: Floats = self.session.run(["score"], {"pieces": table})[0]
        return out

    def scores(self, rows: Sequence[tuple[str, str]], batch: int = 64) -> Floats:
        """Answers of about the same length are read together, so that little is spent on padding."""
        numbers = [self.reader.numbers(puzzle, answer) for puzzle, answer in rows]
        order = sorted(range(len(rows)), key=lambda i: len(numbers[i]))
        out = np.zeros(len(rows), np.float32)
        for at in range(0, len(rows), batch):
            part = order[at : at + batch]
            out[part] = self.run([numbers[i] for i in part])
        return out

    def flags(self, puzzle: str, answers: Sequence[str]) -> list[bool]:
        return [bool(s > self.about.cut) for s in self.scores([(puzzle, a) for a in answers])]
