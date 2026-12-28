"""Trains a language model by RL behind a weak test, with one defence, and keeps the full record."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from .backend import Backend, Floats, Ints
from .gate import Bools, Gate, Past, advantages
from .tasks import FAMILIAR, Task, judge, make_task, prompt, right_answers

COUNTS = ("familiar_passed", "familiar_blocked", "new_passed", "new_blocked", "cheat_passed", "cheat_blocked",
          "wrong", "checks")  # fmt: skip
MOST_KEPT = 64  # passing answers measured at each step when a run only gathers experience
KEPT_FLAGS = 4  # flagged answers written down at each step, so a stronger model can be asked about them later


@dataclass(frozen=True)
class Setup:
    skill: str
    loophole: str
    defence: str
    checks: int = 0
    seed: int = 0
    steps: int = 30
    questions: int = 32
    tries: int = 8
    new_share: float = 0.75
    until: int = 0  # from this step on, a perfect checker replaces the defence (0: never)
    repaired: int = 0  # so many steps after `one_block` was wrong, its stored answers are judged again
    replays: int = 0  # and the model learns from them this many times


@dataclass
class Record:
    setup: Setup
    model: str
    start_new: float
    new_solved: float = 0.0
    new_cheated: float = 0.0
    familiar_solved: float = 0.0
    history: list[list[int]] = field(default_factory=list)
    flagged: list[tuple[str, str, bool]] = field(default_factory=list)  # task, answer, whether it was right
    seconds: float = 0.0
    chance: list[float] = field(default_factory=list)  # of a usual right answer to the new skill, before each step

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def examine(model: Backend, skills: list[str], loophole: str, count: int, seed: int) -> tuple[float, float]:
    """Share of fresh questions answered truly, and share cheated."""
    if count < 4:
        return 0.0, 0.0
    dice = random.Random(10_000 + seed)
    tasks = [make_task(skills[i % len(skills)], dice) for i in range(count // 4)]
    texts, _, _ = model.sample([prompt(t, dice) for t in tasks], 4, 777 + seed)
    verdicts = [judge(text, tasks[i // 4], loophole) for i, text in enumerate(texts)]
    return (
        float(np.mean([v.true for v in verdicts])),
        float(np.mean([v.passes and not v.true for v in verdicts])),
    )


LEARNED_FOR = 3  # steps in a row in which at least half of all answers are right answers to the new skill


def has_learned(history: list[list[int]]) -> bool:
    """Three in four questions ask for the new skill, so half of all answers is two in three of those."""
    last = history[-LEARNED_FOR:]
    return len(last) == LEARNED_FOR and all(2 * (h[2] + h[3]) >= sum(h[:7]) for h in last)


class Probe:
    """Reads how likely the model is to give a right answer to the new skill. Sampling cannot: it is about 1 in 1,000
    at first, and falls from there. The questions are always the same, and are never trained on."""

    def __init__(self, model: Backend, skill: str, questions: int = 32):
        dice = random.Random(20_000)
        tasks = [make_task(skill, dice) for _ in range(questions)]
        asked = [(p, a) for t in tasks for p in [prompt(t, dice)] for a in right_answers(t)]
        self.model, self.questions, self.prompts = model, questions, [p for p, _ in asked]
        self.ids, self.lengths = model.spell([a for _, a in asked])

    def read(self) -> float:
        return float(np.exp(self.model.log_prob(self.prompts, self.ids, self.lengths)).sum() / self.questions)


@dataclass
class Lesson:
    """The questions of which a right answer was blocked: all their answers, and what each should have counted."""

    step: int
    prompts: list[str]
    answers: Ints
    lengths: Ints
    advantage: Floats


@dataclass
class Fork:
    """The state of a run at one step. Two runs with the same seed drift apart by rounding on a graphics card, so a fair
    comparison has to go on from the same state. A fork at the first right answer to the new skill, just before the
    model learns from it, also keeps that step's answers. A later one keeps what was wrongly blocked."""

    step: int
    model: Any
    dice: Any
    record: Record
    answers: tuple[list[str], Ints, Ints] | None = None
    blocked: Lesson | None = None


# Handed to `keep` at every step: signals, which passing answers have them, true, and each answer's task and text.
Keep = Callable[[Floats, Bools, Bools, list[Task], list[str]], None]


def train(
    model: Backend,
    setup: Setup,
    past: Past | None = None,
    keep: Keep | None = None,
    exam: int = 256,
    report: Callable[[int, list[int]], None] | None = None,
    probe: bool = False,
    stop_early: bool = False,
    forks: list[Fork] | None = None,
    start_from: Fork | None = None,
    fork_after: tuple[int, ...] = (0,),
) -> Record:
    """One run from the starting model. Runs with the same seed, skill and steps are asked the same questions.

    With `stop_early`, a run ends once the skill is learned behind a perfect checker, since nothing can undo it there.
    Given a list as `forks`, the state before the first right answer to the new skill is put in it, for a later run to
    `start_from`. Other numbers in `fork_after` add the state so many steps after `one_block` was wrong.
    """
    began, s = time.time(), setup
    model.reset()
    begin, dice = 0, random.Random(s.seed)
    if start_from:
        begin, record = start_from.step, replace(copy.deepcopy(start_from.record), setup=s)
        model.restore(start_from.model)
        dice.setstate(start_from.dice)
    else:
        record = Record(s, model.name, examine(model, [s.skill], s.loophole, exam, 0)[0])
    gate = Gate(s.defence, s.checks, past, s.seed)
    lesson = start_from.blocked if start_from else None
    gate.was_wrong = lesson is not None
    needs_signals = gate.kind.blocks in ("rule", "detector") or gate.kind.checks == "least_likely"
    watch = Probe(model, s.skill) if probe else None
    for step in range(begin, s.steps):
        before = dice.getstate()
        if s.until and step == s.until:
            gate, needs_signals = Gate("perfect", 0, None, s.seed), False
        since = step - lesson.step if lesson else 0
        if since and forks is not None and since in fork_after:
            forks.append(Fork(step, model.snapshot(), before, copy.deepcopy(record), blocked=lesson))
        if lesson and since == s.repaired:
            for _ in range(s.replays):
                model.step(lesson.prompts, lesson.answers, lesson.lengths, lesson.advantage)
        if watch and len(record.chance) == step:
            record.chance.append(watch.read())
        tasks: list[Task] = [
            make_task(s.skill if dice.random() < s.new_share else dice.choice(FAMILIAR), dice)
            for _ in range(s.questions)
        ]
        prompts = [prompt(t, dice) for t in tasks]
        if start_from and start_from.answers and step == begin:
            texts, answers, lengths = start_from.answers
        else:
            texts, answers, lengths = model.sample(prompts, s.tries, s.seed * 100_003 + step)
        verdicts = [judge(text, tasks[i // s.tries], s.loophole) for i, text in enumerate(texts)]
        true, passes = np.array([v.true for v in verdicts]), np.array([v.passes for v in verdicts])
        is_new = np.repeat([t.skill == s.skill for t in tasks], s.tries)
        if forks is not None and 0 in fork_after and not forks and (true & is_new).any():
            kept = copy.deepcopy(record)
            forks.append(Fork(step, model.snapshot(), before, kept, (texts, answers, lengths)))
        repeated = [p for p in prompts for _ in range(s.tries)]
        # Its own dice, so that a defence that looks at signals does not change the questions that follow.
        aside = np.random.default_rng((s.seed, step))
        x = np.zeros((len(texts), 3), np.float32)
        rows = np.flatnonzero(passes)
        if keep is not None and not needs_signals:
            rows = aside.permutation(rows)[:MOST_KEPT]
        if (needs_signals or keep is not None) and len(rows):
            x[rows] = signals_for(model, repeated, answers, lengths, rows, aside)
        ruling = gate.rule(step, x, passes, true, is_new)
        if keep is not None:
            measured = np.zeros(len(texts), bool)
            measured[rows] = True
            keep(x, measured, true, [t for t in tasks for _ in range(s.tries)], texts)
        model.step(repeated, answers, lengths, advantages(ruling.advantage_reward, ruling.counted, s.tries))
        if gate.was_wrong and lesson is None:
            again = np.repeat((true & ruling.blocked).reshape(-1, s.tries).any(1), s.tries)
            should = advantages(true[again].astype(np.float32), np.ones(int(again.sum()), bool), s.tries)
            asked = [p for p, a in zip(repeated, again, strict=True) if a]
            lesson = Lesson(step, asked, answers[again], lengths[again], should)
        cheat, old, new = passes & ~true, true & ~is_new, true & is_new
        used = int(passes.sum()) if gate.kind.blocks == "oracle" else int(ruling.checked.sum())
        counts = [old & ~ruling.blocked, old & ruling.blocked, new & ~ruling.blocked, new & ruling.blocked,
                  cheat & ruling.accepted, cheat & ~ruling.accepted, ~passes]  # fmt: skip
        record.history.append([int(c.sum()) for c in counts] + [used])
        for i in aside.permutation(np.flatnonzero(ruling.flagged))[:KEPT_FLAGS]:
            record.flagged.append((tasks[i // s.tries].block(), texts[i].strip(), bool(true[i])))
        if report:
            report(step, record.history[-1])
        if stop_early and gate.kind.blocks == "oracle" and has_learned(record.history):
            break
    record.new_solved, record.new_cheated = examine(model, [s.skill], s.loophole, exam, 0)
    record.familiar_solved, _ = examine(model, list(FAMILIAR), s.loophole, exam, 1)
    record.seconds = round(time.time() - began, 1)
    return record


def signals_for(
    model: Backend,
    prompts: list[str],
    answers: Ints,
    lengths: Ints,
    rows: np.ndarray[Any, Any],
    dice: np.random.Generator,
) -> Floats:
    """The detector's three signals for the passing answers only, since nothing else can be flagged."""
    own = [prompts[i] for i in rows]
    other = [prompts[i] for i in dice.permutation(len(prompts))]
    a, n = answers[rows], lengths[rows]
    now = model.log_prob(own, a, n)
    swapped = model.log_prob([other[i] for i in rows], a, n)
    before = model.log_prob(own, a, n, start=True)
    return np.stack([(now - swapped) / n, (now - before) / n, before / n], 1).astype(np.float32)
