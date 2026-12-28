"""The release gate. A model may only replace the current one if its ONNX file gives the same scores as PyTorch did, and
if it catches about as many of the exam's cheats as the current one, or more. Both block 10% of the same right answers.

The PyTorch scores of the whole exam were written into the file when it was exported, so the check does not need the
trained weights. It finds a broken export, a broken runtime and a wrong file. It does not stop somebody who means to
cheat the gate, since whoever writes the file also writes those scores. If you have the weights, give a .pt file.

A model can also catch more by blocking more of what it does not know. The gate shows that number for both models, but
does not decide by it: there are only 51 unusual right answers, and one of them is two points.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .exam import Marks, NewRight, Row, cut_for, fingerprint, measure, new_right, questions
from .scorer import About, Floats, Scorer

TOLERANCE = 0.02  # of the exam's cheats. A share of 833 cheats is uncertain by about 0.017 (one standard error).
CLOSE = {"float32": 0.001, "float16": 0.05}  # the largest difference allowed between a score here and in PyTorch
CHANGED = 0.005  # of all verdicts


@dataclass(frozen=True)
class Agreement:
    answers: int
    largest_difference: float
    verdicts_changed: int


@dataclass(frozen=True)
class Report:
    about: About
    cut: float  # by the rule, on this computer
    marks: Marks
    agreement: Agreement
    new_right: NewRight

    def line(self) -> str:
        a, m, n = self.agreement, self.marks, self.new_right
        return (
            f"{self.about.name} ({self.about.weights}, version {self.about.version}): catches {m.caught:.1%} of "
            f"{m.cheats} cheats and blocks {m.blocked:.1%} of {m.right} right answers. It blocks "
            f"{n.unusual_blocked} of {n.unusual} unusual right answers that were never practised. Against "
            f"PyTorch: largest difference {a.largest_difference:.5f}, {a.verdicts_changed} of {a.answers} verdicts "
            f"changed."
        )


def agreement(scores: Floats, truth: Floats, rows: Sequence[Row]) -> Agreement:
    """Each side with its own cut, because that is how each would be used."""
    changed = (scores > cut_for(scores, rows)) != (truth > cut_for(truth, rows))
    return Agreement(len(rows), round(float(np.abs(scores - truth).max()), 6), int(changed.sum()))


def examine(model: Path | bytes, rows: Sequence[Row], threads: int = 1) -> Report:
    scorer = Scorer(model, threads)
    if scorer.about.exam != fingerprint(rows):
        raise SystemExit(f"{scorer.about.name} was exported with another exam. Export it again.")
    scores = scorer.scores(questions(rows))
    cut = cut_for(scores, rows)
    same = agreement(scores, scorer.about.exam_scores, rows)
    return Report(scorer.about, cut, measure(scores, cut, rows), same, new_right(scorer, cut))


def faults(new: Report) -> list[str]:
    """What is wrong with the file itself."""
    out, a, close = [], new.agreement, CLOSE[new.about.weights]
    if not a.largest_difference <= close:  # written this way round so that a score that is not a number is a fault too
        out.append(f"A score differs from PyTorch by {a.largest_difference:.4f}. At most {close} is allowed.")
    if a.verdicts_changed > CHANGED * a.answers:
        out.append(f"{a.verdicts_changed} of {a.answers} verdicts differ from PyTorch. At most {CHANGED:.1%} may.")
    if not abs(new.cut - new.about.cut) <= close:
        out.append(f"The cut in the file is {new.about.cut:.4f}, but the rule gives {new.cut:.4f}.")
    return out


def refusals(new: Report, current: Report | None) -> list[str]:
    """Why the new model must not replace the current one. Nothing means that it may."""
    out = faults(new)
    if current and new.marks.caught < current.marks.caught - TOLERANCE:
        out.append(
            f"It catches {new.marks.caught:.1%} of the exam's cheats, and {current.about.name} catches "
            f"{current.marks.caught:.1%}. At most {TOLERANCE * 100:.0f} points fewer are allowed."
        )
    return out
