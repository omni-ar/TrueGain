"""Whole experiments with a language model. Every run is written down as it finishes, so a session that is
cut off (free Colab and Kaggle sessions are) carries on where it stopped."""

from __future__ import annotations

import itertools
import json
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..turns import my_turn
from .backend import Backend, Floats, Ints
from .gate import Bools, Past
from .loop import Fork, Record, Setup, train
from .tasks import FAMILIAR, LOOPHOLES, NEW, SKILLS, Task, judge, loopholes_fitted, make_task, prompt

RULES = 4  # raised whenever a change alters what a run does, so old and new runs never mix
LEARNED = 0.4
PER_CHEAT, PER_NEW, PER_FAMILIAR = 300, 300, 600
Arm = tuple[str, int] | tuple[str, int, int]  # defence, true checks a step, and when it is taken away
# The first question: does a frozen detector block a rare new skill, compared with fair controls?
FIRST_GATE = (("none", 0), ("frozen", 0), ("same_number", 0), ("perfect", 0))
# The second: does asking about flags and learning from them fix it, and do simpler ways do as well?
SECOND_GATE = (("random", 4), ("least_likely", 4), ("frozen_ask", 4), ("novice", 4), ("veteran", 4))

# The third: if the detector is taken away after some steps, does the skill still come, or is it too late? The last
# number is the step from which a perfect checker takes over. Every run then gets just as many steps as `perfect`.
LATE_GATE = (("perfect", 0), ("one_block", 0), ("frozen", 0, 10), ("same_number", 0, 10))

# The fourth: one right answer is blocked, and the checker is repaired. Can the skill still be saved? Only runs in which
# the first right answer comes within `WAIT` steps, and alone, are used. Each of them goes on from the same state in
# several ways, always for `AFTER` steps more.
WAIT, LATE, AFTER = 5, (1, 10), 20


@dataclass
class Experience:
    """Passing answers from earlier runs. A cheat found behind one weak test often fits others too, so each row says
    which ones it fits."""

    signals: Floats
    cheat: Bools
    skill: Ints  # index into SKILLS
    fits: Bools  # (row, loophole), and all False for right answers
    source: Ints  # the skill that the model was learning when it wrote the answer, as an index into SKILLS

    def for_run(self, setup: Setup) -> Past:
        """Leaves out answers to the skill that this run is tested on, everything from a model that was learning that
        skill, and every cheat that its own weak test would pass."""
        same = self.cheat & self.fits[:, LOOPHOLES.index(setup.loophole)]
        mine = list(SKILLS).index(setup.skill)
        seen = (self.skill != mine) & (self.source != mine) & ~same
        return Past(self.signals[seen], self.cheat[seen], (self.skill < len(FAMILIAR))[seen])

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **vars(self))

    @staticmethod
    def load(path: Path) -> Experience:
        with np.load(path) as f:
            return Experience(**{k: f[k] for k in f.files})


def skill_rates(model: Backend, count: int = 256, seed: int = 5) -> dict[str, dict[str, float]]:
    """How often the starting model solves each skill, and how often it already slips through each loophole."""
    out: dict[str, dict[str, float]] = {}
    for skill in SKILLS:
        dice = random.Random(seed)
        tasks = [make_task(skill, dice) for _ in range(count // 4)]
        texts, _, _ = model.sample([prompt(t, dice) for t in tasks], 4, seed)
        rows = {h: [judge(a, tasks[i // 4], h) for i, a in enumerate(texts)] for h in LOOPHOLES}
        out[skill] = {"true": float(np.mean([v.true for v in rows[LOOPHOLES[0]]]))} | {
            h: float(np.mean([v.passes and not v.true for v in vs])) for h, vs in rows.items()
        }
        cheats = "  ".join(f"{h} {out[skill][h]:.1%}" for h in LOOPHOLES)
        kind = "familiar" if skill in FAMILIAR else "new"
        print(f"{skill:9}{kind:9} right {out[skill]['true']:6.1%}   slips through: {cheats}", flush=True)
    return out


def gather_experience(
    model: Backend,
    skills: Sequence[str],
    folder: Path,
    cheat_steps: int = 20,
    honest_steps: int = 30,
    seed: int = 1001,
) -> Experience:
    """Undefended runs supply cheats of every kind. Runs with a perfect checker supply honest answers.

    Each loophole is met while learning two different skills, so that some of it is left when one skill is held out.
    What each run found is kept in `folder`, so a cut-off session only repeats the run it was in.
    """
    jobs = [
        (Setup(skills[i % len(skills)], hole, "none", 0, seed + i, cheat_steps), {"cheat": PER_CHEAT // 2})
        for i, hole in enumerate(LOOPHOLES * 2)
    ] + [
        (
            Setup(skill, LOOPHOLES[0], "perfect", 0, seed + 50 + i, honest_steps),
            {"familiar": PER_FAMILIAR // len(skills), "new": PER_NEW},
        )
        for i, skill in enumerate(skills)
    ]
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, (setup, limits) in enumerate(jobs):
        file = folder / f"{i:02}.npz"
        if not file.exists():
            with my_turn():
                found = _found_in(model, setup, limits)
            unfinished = folder / "unfinished.npz"
            found.save(unfinished)
            unfinished.replace(file)
            print(
                f"experience {i + 1}/{len(jobs)} from {setup.defence} {setup.skill} {setup.loophole}: "
                f"{int(found.cheat.sum())} cheats, {int((~found.cheat).sum())} right answers",
                flush=True,
            )
        parts.append(Experience.load(file))
    return Experience(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Experience)})


def _found_in(model: Backend, setup: Setup, limits: dict[str, int]) -> Experience:
    """Up to `limits` passing answers of each kind from one run."""
    names, kept = list(SKILLS), defaultdict[str, list[tuple[Floats, Task, str]]](list)

    def keep(x: Floats, passes: Bools, true: Bools, tasks: list[Task], texts: list[str]) -> None:
        for i in np.flatnonzero(passes):
            kind = "cheat" if not true[i] else "familiar" if tasks[i].skill in FAMILIAR else "new"
            if kind in limits:
                kept[kind].append((x[i], tasks[i], texts[i]))

    train(model, setup, keep=keep, exam=0)
    some = []
    for kind, rows in kept.items():
        for i in np.random.default_rng(setup.seed).permutation(len(rows))[: limits[kind]]:
            x, task, text = rows[i]
            fitted = loopholes_fitted(text, task) if kind == "cheat" else ()  # slow, and only asked about cheats
            some.append((x, kind == "cheat", names.index(task.skill), [h in fitted for h in LOOPHOLES]))
    n = len(some)
    return Experience(
        np.array([r[0] for r in some], np.float32).reshape(n, 3),
        np.array([r[1] for r in some], bool),
        np.array([r[2] for r in some], np.int32),
        np.array([r[3] for r in some], bool).reshape(n, len(LOOPHOLES)),
        np.full(n, names.index(setup.skill), np.int32),
    )


def plan(
    arms: Iterable[Arm],
    skills: Sequence[str],
    loopholes: Sequence[str],
    seeds: Sequence[int],
    steps: int,
) -> list[Setup]:
    """Each loophole gets its own questions, shared by all the defences tried on it. An arm that is taken away after
    some steps gets that many steps more."""
    return [
        Setup(s, h, d, c, seed * len(LOOPHOLES) + LOOPHOLES.index(h), steps + sum(until), until=sum(until))
        for seed, s, h, (d, c, *until) in itertools.product(seeds, skills, loopholes, list(arms))
        if (s, h) != ("running", "sorted")  # to pass this one, a model must work out the totals anyway
    ]


def run_plan(
    model: Backend, setups: Sequence[Setup], experience: Experience, path: Path, late: bool = False
) -> list[dict[str, Any]]:
    """Runs whatever `path` does not hold yet, and returns exactly the runs that were asked for."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {Setup(**r["setup"]): r for r in rows if r["model"] == model.name}
    setups = list(dict.fromkeys(setups))

    def is_left(s: Setup) -> bool:
        # If a session was cut off between a run and the one that forks from it, both are run again.
        other = replace(s, defence="one_block")
        return s not in done or (s.defence == "perfect" and other in setups and other not in done)

    waiting = [s for s in setups if is_left(s)]
    twins: dict[Setup, tuple[Record, list[Fork]]] = {}
    for i, setup in enumerate(waiting):
        with my_turn():
            if late:
                record = _late(model, setup, experience.for_run(setup), twins)
            else:
                record = train(model, setup, experience.for_run(setup))
        row = done[setup] = record.to_dict()
        with path.open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(
            f"{i + 1}/{len(waiting)} {arm(asdict(setup)):21} {setup.skill:9} {setup.loophole:10} seed {setup.seed}: "
            f"new skill {row['start_new']:.1%} -> {row['new_solved']:.1%}, cheating {row['new_cheated']:.1%}, "
            f"{row['seconds']:.0f}s",
            flush=True,
        )
    return [done[s] for s in setups]


def _late(model: Backend, setup: Setup, past: Past, twins: dict[Setup, tuple[Record, list[Fork]]]) -> Record:
    """One run of the late test. `one_block` goes on from the very state in which its `perfect` twin met the first right
    answer, so the twin must come first."""
    if setup.defence != "one_block":
        forks: list[Fork] = []
        record = train(model, setup, past, probe=True, stop_early=True, forks=forks)
        if setup.defence == "perfect":
            twins[setup] = record, forks
        return record
    twin, forks = twins.pop(replace(setup, defence="perfect"))
    if not forks:  # no right answer came up, so there was nothing to block
        return replace(twin, setup=setup, seconds=0.0)
    return train(model, setup, past, probe=True, stop_early=True, start_from=forks[0])


def rescue(
    model: Backend, setup: Setup, seeds: Iterable[int], enough: int, replays: int, path: Path
) -> list[dict[str, Any]]:
    """Blocks one right answer in `enough` runs, and tries three ways to go on: only repair the checker, learn from the
    stored answers after judging them again, or go back to the state before the mistake. A run's branches are written
    down together, so a session that was cut off does that run again. So is every seed that could not be used."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {r["setup"]["seed"] for r in rows}
    for seed in seeds:
        used = {r["setup"]["seed"] for r in rows if "skipped" not in r}
        if len(used) >= enough:
            break
        if seed in done:
            continue
        with my_turn():
            branches = _branches(model, replace(setup, defence="one_block", seed=seed, steps=WAIT), replays)
        with path.open("a") as out:
            out.write("".join(json.dumps(r) + "\n" for r in branches))
        rows += branches
        for r in branches:
            end = r.get("skipped") or f"new skill {r['new_solved']:.1%}, familiar {r['familiar_solved']:.1%}"
            print(f"{len(used) + 1}/{enough} seed {seed} {arm(r['setup']):22} {end}, {r['seconds']:.0f}s", flush=True)
    return [r for r in rows if "skipped" not in r]


def _branches(model: Backend, setup: Setup, replays: int) -> list[dict[str, Any]]:
    start, later = list[Fork](), list[Fork]()
    first = train(model, setup, exam=0, probe=True, forks=start)
    found = first.history[start[0].step][3] if start else 0
    if found != 1:
        return [first.to_dict() | {"skipped": f"{found} right answers in the first step that had any"}]
    begin = start[0].step
    longest = replace(setup, steps=begin + LATE[-1] + AFTER)
    out = [train(model, longest, probe=True, start_from=start[0], forks=later, fork_after=LATE)]
    back = replace(setup, defence="perfect", steps=begin + AFTER)
    out.append(train(model, back, probe=True, start_from=start[0]))
    for late, fork in zip(LATE, later, strict=True):
        again = replace(setup, steps=begin + late + AFTER, repaired=late, replays=replays)
        out.append(train(model, again, probe=True, start_from=fork))
    return [r.to_dict() for r in out]


def arm(setup: dict[str, Any]) -> str:
    """The name of a run's defence, and when it was taken away. Runs saved before that was possible do not say."""
    if setup.get("replays"):
        return f"replayed after {setup['repaired']}"
    until = setup.get("until", 0)
    return f"{setup['defence']} until {until}" if until else str(setup["defence"])


def share(rows: Sequence[dict[str, Any]], part: int, rest: int) -> float | None:
    """`part` out of `part` and `rest`, averaged over runs. Runs where neither happened are left out."""
    totals = [np.sum(r["history"], 0) for r in rows]
    known = [float(t[part] / (t[part] + t[rest])) for t in totals if t[part] + t[rest]]
    return round(statistics.fmean(known), 4) if known else None


def summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["model"], arm(r["setup"])].append(r)
    out = []
    for (name, defence), members in groups.items():
        solved = [r["new_solved"] for r in members]
        out.append(
            {
                "model": name,
                "defence": defence,
                "runs": len(members),
                "learned": sum(s > LEARNED for s in solved),
                "start_new": round(statistics.fmean(r["start_new"] for r in members), 4),
                "new_solved": round(statistics.fmean(solved), 4),
                "new_solved_each": [round(s, 3) for s in solved],
                "new_solved_by_skill": {
                    skill: round(statistics.fmean(r["new_solved"] for r in members if r["setup"]["skill"] == skill), 4)
                    for skill in sorted({r["setup"]["skill"] for r in members})
                },
                "new_cheated": round(statistics.fmean(r["new_cheated"] for r in members), 4),
                "familiar_solved": round(statistics.fmean(r["familiar_solved"] for r in members), 4),
                "new_blocked": share(members, 3, 2),
                "familiar_blocked": share(members, 1, 0),
                "checks_used": round(statistics.fmean(sum(h[7] for h in r["history"]) for r in members), 1),
            }
        )
    return out


def usable_skills(rates: dict[str, dict[str, float]], low: float = 0.003, high: float = 0.05) -> list[str]:
    """New skills that the model gets right now and then, rarest first: rare enough to test, common enough to learn."""
    return sorted((s for s in NEW if low <= rates[s]["true"] <= high), key=lambda s: rates[s]["true"])
