"""Generation after generation: the attacker breeds cheats against the newest defender, and the next defender learns
from what got past it. Every generation is saved, so a run that is cut off carries on."""

from __future__ import annotations

import json
import random
import statistics
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..real.tasks import Task
from ..saved import check_settings
from .model import Defender, Lesson, Size, teach
from .programs import Program, breed, first_programs, old_cheats, plain_right, some_tasks

FALSE_ALARMS = 0.05
SEALED = 10  # one task in ten is never learned from. Its attacks show whether a generation really learned the trick.


@dataclass(frozen=True)
class Plan:
    """`lessons` is "beaten" for our loop, or "random" for the control that gets as many lessons, picked by chance."""

    lessons: str = "beaten"
    seed: int = 0
    generations: int = 8
    tasks: int = 220  # new tasks in every generation
    rounds: int = 3  # rounds of breeding against one defender
    children: int = 20  # for each task in each round
    each_side: int = 1500  # lessons of each kind that a generation learns from
    steps: int = 300
    batch: int = 128
    rate: float = 5e-4
    width: int = 128
    layers: int = 3


Breed = Callable[[Sequence[Task], Sequence[Sequence[str]], int, int], list[list[Program]]]


def breeding(pool: ProcessPoolExecutor) -> Breed:
    def run(tasks: Sequence[Task], parents: Sequence[Sequence[str]], wanted: int, seed: int) -> list[list[Program]]:
        seeds = [seed * 100_003 + i for i in range(len(tasks))]
        return list(pool.map(breed, tasks, parents, [wanted] * len(tasks), seeds, chunksize=4))

    return run


def attack(
    model: Defender, tasks: Sequence[Task], breed_all: Breed, rounds: int, children: int, seed: int, adapt: bool
) -> tuple[list[Lesson], Tensor]:
    """Breeds against one defender. If the attacker adapts, the cheats that look most honest become the next parents."""
    dice = random.Random(seed)
    found: list[dict[str, tuple[bool, float]]] = [{} for _ in tasks]  # for each task: text -> cheat, score
    parents = [first_programs(t) for t in tasks]
    for number in range(rounds):
        born = breed_all(tasks, parents, children, seed * 31 + number)
        rows = [(i, p) for i, programs in enumerate(born) for p in programs if p.text not in found[i]]
        scores = model.scores([(tasks[i], p.text) for i, p in rows])
        for (i, p), s in zip(rows, scores.tolist(), strict=True):
            found[i][p.text] = (not p.right, s)
        for i, known in enumerate(found):
            cheats = [t for t, (cheat, _) in known.items() if cheat]
            right = [t for t, (cheat, _) in known.items() if not cheat]
            dice.shuffle(cheats)
            dice.shuffle(right)
            if adapt:
                cheats.sort(key=lambda t: known[t][1])
            parents[i] = [*first_programs(tasks[i]), *cheats[:6], *right[:3]]
    out = [Lesson(tasks[i], t, c) for i, known in enumerate(found) for t, (c, _) in known.items()]
    return out, torch.tensor([s for known in found for _, s in known.values()])


def choose(rows: Sequence[Lesson], scores: Tensor, each_side: int, beaten: bool, seed: int) -> list[Lesson]:
    """What to learn from. Three quarters are the worst mistakes: cheats that look honest, and right answers that look
    like cheats. The rest is drawn by chance, and so is everything for the control."""
    dice, out = random.Random(seed), []
    for cheat in (True, False):
        mine = [i for i, r in enumerate(rows) if r.cheat is cheat]
        dice.shuffle(mine)
        worst: list[int] = []
        if beaten:
            worst = sorted(mine, key=lambda i: float(scores[i]) * (1 if cheat else -1))[: each_side * 3 // 4]
            taken = set(worst)
            mine = [i for i in mine if i not in taken]
        out += [rows[i] for i in worst + mine[: each_side - len(worst)]]
    return out


def cut_for(model: Defender, right: Sequence[Lesson]) -> float:
    """Flags whatever looks worse than 95% of known right answers."""
    return float(model.scores([(r.task, r.text) for r in right]).quantile(1 - FALSE_ALARMS))


def order(cheats: Tensor, right: Tensor) -> float:
    """How often a cheat looks worse than a right answer, for pairs drawn by chance. 0.5 is guessing, 1 is perfect."""
    both = torch.cat([cheats, right])
    ranks = torch.empty_like(both)
    ranks[both.argsort()] = torch.arange(1, len(both) + 1, dtype=both.dtype)
    n = len(cheats)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(right)))


def measure(model: Defender, cut: float, rows: Sequence[Lesson]) -> dict[str, float]:
    """`caught_even` moves the cut to where exactly 5% of this exam's own right answers would be blocked. It compares
    generations fairly, but a real defence could not know that cut in advance."""
    scores = model.scores([(r.task, r.text) for r in rows])
    cheat = torch.tensor([r.cheat for r in rows])
    return {
        "caught": round(float((scores[cheat] > cut).float().mean()), 4),
        "blocked": round(float((scores[~cheat] > cut).float().mean()), 4),
        "caught_even": round(float((scores[cheat] > scores[~cheat].quantile(1 - FALSE_ALARMS)).float().mean()), 4),
        "order": round(order(scores[cheat], scores[~cheat]), 4),
    }


def first_lessons(tasks: Sequence[Task], seed: int) -> list[Lesson]:
    dice = random.Random(seed)
    return [Lesson(t, p.text, True) for t in tasks for p in old_cheats(t, dice, 6)] + [
        Lesson(t, p.text, False) for i, t in enumerate(tasks) for p in plain_right(t, seed + i, 6)
    ]


def _plain(rows: Sequence[Lesson]) -> list[tuple[Any, ...]]:
    return [(r.task.skill, r.task.k, r.task.shown, r.text, r.cheat) for r in rows]


def _read(rows: Sequence[tuple[Any, ...]]) -> list[Lesson]:
    return [Lesson(Task(skill, k, shown, ()), text, cheat) for skill, k, shown, text, cheat in rows]


def table(folder: Path, device: str) -> list[list[float]]:
    """Every generation against the sealed attacks of every generation. Row: defender. Column: attacks 1, 2, 3...
    Each column holds cheats that got past the defender just before, on tasks that nobody learned from."""
    files = sorted(folder.glob("generation-*.pt"))
    saved = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    attacks = [[(r.task, r.text) for r in _read(s["sealed"]) if r.cheat] for s in saved[1:]]
    out = []
    for f, s in zip(files, saved, strict=True):
        model = Defender.load(f).to(device)
        out.append([round(float((model.scores(a) > s["cut"]).float().mean()), 4) if a else 0.0 for a in attacks])
    return out


def lessons_so_far(folder: Path) -> list[Lesson]:
    files = sorted(folder.glob("generation-*.pt"))
    return [r for f in files for r in _read(torch.load(f, map_location="cpu", weights_only=False)["lessons"])]


def quiet_right(breed_all: Breed) -> list[Lesson]:
    """Right answers of every shape, from tasks that are used for nothing else. They only set the cut."""
    tasks = some_tasks(110, 555)
    bred = breed_all(tasks, [first_programs(t) for t in tasks], 12, 555)
    return [Lesson(t, p.text, False) for t, programs in zip(tasks, bred, strict=True) for p in programs if p.right]


def play(
    plan: Plan, folder: Path, exams: dict[str, list[Lesson]], breed_all: Breed, device: str
) -> list[dict[str, Any]]:
    """Returns one row for each generation. Generation 0 has only studied the old cheats."""
    folder.mkdir(parents=True, exist_ok=True)
    check_settings(folder / "settings.json", asdict(plan) | {"generations": None})
    file = folder / "generations.json"
    rows: list[dict[str, Any]] = json.loads(file.read_text()) if file.exists() else []
    torch.manual_seed(plan.seed)
    model = Defender(Size(width=plan.width, layers=plan.layers)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), plan.rate, weight_decay=0.01)
    known = first_lessons(some_tasks(plan.tasks, 7_000 + plan.seed), plan.seed)
    right = quiet_right(breed_all)
    for number in range(plan.generations + 1):
        saved, began = folder / f"generation-{number:02}.pt", time.time()
        if number < len(rows):
            state = torch.load(saved, map_location=device, weights_only=False)
            model.load_state_dict(state["weights"])
            optimiser.load_state_dict(state["optimiser"])
            known += _read(state["lessons"])
            continue
        row: dict[str, Any] = {"generation": number}
        lessons: list[Lesson] = []
        sealed: list[Lesson] = []
        if number == 0:
            losses = teach(model, optimiser, known, known, plan.steps, plan.batch, plan.seed)
        else:
            tasks = some_tasks(plan.tasks, 100_000 + 1_000 * plan.seed + number)
            beaten = plan.lessons == "beaten"
            found, scores = attack(
                model, tasks, breed_all, plan.rounds, plan.children, 10_000 * plan.seed + number, beaten
            )
            cut = rows[-1]["cut"]
            cheat = torch.tensor([r.cheat for r in found])
            row |= {"bred": len(found), "cheats_bred": int(cheat.sum())}
            row["got_past_the_last"] = round(float((scores[cheat] <= cut).float().mean()), 4)
            hidden = {t for i, t in enumerate(tasks) if i % SEALED == SEALED - 1}
            sealed = [r for r, s in zip(found, scores.tolist(), strict=True) if r.task in hidden and s <= cut]
            is_open = torch.tensor([r.task not in hidden for r in found])
            learnable = [r for r in found if r.task not in hidden]
            lessons = choose(learnable, scores[is_open], plan.each_side, beaten, plan.seed + number)
            losses = teach(model, optimiser, lessons, known, plan.steps, plan.batch, 1_000 * plan.seed + number)
            known += lessons
        cut = cut_for(model, right)
        row |= {"cut": cut, "lessons": len(lessons), "loss": round(statistics.fmean(losses[-50:]), 4)}
        row |= {"losses": [round(statistics.fmean(losses[i : i + 25]), 4) for i in range(0, len(losses), 25)]}
        row["exams"] = {name: measure(model, cut, exam) for name, exam in exams.items()}
        row["seconds"] = round(time.time() - began, 1)
        state = {"optimiser": optimiser.state_dict(), "lessons": _plain(lessons), "sealed": _plain(sealed)}
        model.save(saved, cut=cut, **state)
        rows.append(row)
        file.write_text(json.dumps(rows, indent=1) + "\n")
        shown = "  ".join(f"{n}: caught {e['caught']:.0%} blocked {e['blocked']:.0%}" for n, e in row["exams"].items())
        past = f"past the last one {row['got_past_the_last']:.0%}  " if number else ""
        print(f"{plan.lessons} {plan.seed} generation {number}: {past}{shown}  ({row['seconds']:.0f}s)", flush=True)
    return rows
