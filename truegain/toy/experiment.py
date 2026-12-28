"""The toy experiments, from pretraining to the numbers that are published.

Everything slow is cached in `runs/`. The small summaries in `results/` are what the README and the site read.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from ..saved import check_settings
from ..turns import my_turn
from .defences import DEFENCES, GENERATIONS
from .fleet import Weights
from .start import gather_experience, pretrain, success
from .tasks import FAMILIAR, LOOPHOLES, SKILLS
from .train import BATCH, COUNTS, Experience, Run, train

RUNS, RESULTS = Path("runs"), Path("results")
RULES = 3  # raised whenever a change alters what a run does, so old and new runs never mix
LEARNED = 0.4
TOGETHER = 26  # two whole conditions; more than this spills out of 4 GB and gets slower
EXPOSURES = (0.006, 0.008, 0.01, 0.012, 0.016, 0.02, 0.03, 0.05)
POOL = [[e] * 4 for e in EXPOSURES for _ in range(3)]
RARE = 0.003  # "almost never right": the main comparison uses skills that start closest to this
BY_SKILL = ("defence", "checks", "skill")
NEW_SKILLS = tuple(range(len(FAMILIAR), len(SKILLS)))
Row = dict[str, Any]
Pair = tuple[int, int]  # a starting model and a new skill


def device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        return torch.device("cuda")
    return torch.device("cpu")


class Pool:
    """Starting models with their success rates, and what earlier training on each one taught. Built once."""

    def __init__(self, name: str, exposure: Sequence[Sequence[float]], first_seed: int = 0) -> None:
        self.name, self.exposure = name, exposure
        check_settings(RUNS / f"{name}.settings.json", {"exposure": exposure, "first_seed": first_seed, "rules": RULES})
        path, d = RUNS / f"{name}.pt", device()
        if not path.exists():
            models: list[Weights] = []
            for i in range(0, len(exposure), 6):
                with my_turn():
                    some = exposure[i : i + 6]
                    models += pretrain(range(first_seed + i, first_seed + i + len(some)), some, d)
            with my_turn():
                rates = torch.stack([torch.cat([success([m], seed=s) for m in models]) for s in range(1000, 1500, 100)])
            torch.save({"models": models, "rates": rates.mean(0).tolist()}, path)
        saved = torch.load(path, map_location=d)
        self.models: list[Weights] = saved["models"]
        self.rates: list[list[float]] = saved["rates"]
        self._past: dict[int, Experience] = {}

    def past(self, base: int) -> Experience:
        path = RUNS / f"{self.name}_past_{base}.pt"
        if not path.exists():
            with my_turn():
                torch.save(vars(gather_experience(self.models[base], NEW_SKILLS)), path)
        if base not in self._past:
            self._past[base] = Experience(**torch.load(path, map_location=device()))
        return self._past[base]


def rare_pairs(rates: Sequence[Sequence[float]], per_skill: int = 3) -> list[Pair]:
    """Goes round the new skills, each time taking the unused model that starts closest to RARE on that skill.

    Every pair has a starting model of its own, so the pairs are independent of each other. Only starting rates
    are used, so nothing about the results can influence the choice.
    """
    pairs: list[Pair] = []
    for skill in NEW_SKILLS * per_skill:
        free = [b for b in range(len(rates)) if b not in {b for b, _ in pairs} and rates[b][skill] > 0]
        pairs.append((min(free, key=lambda b: abs(math.log(rates[b][skill] / RARE))), skill))
    return pairs


def spread_pairs(rates: Sequence[Sequence[float]], taken: Sequence[Pair], count: int = 18) -> list[Pair]:
    """More skills on the same models, evenly spread from the rarest start to the most common one."""
    left = [(b, s) for b in sorted({b for b, _ in taken}) for s in NEW_SKILLS if (b, s) not in taken]
    left = sorted((p for p in left if rates[p[0]][p[1]] >= RARE / 10), key=lambda p: rates[p[0]][p[1]])
    count = min(count, len(left))
    return [left[round(i * (len(left) - 1) / max(1, count - 1))] for i in range(count)]


def exposure_for(pool: Pool, skill: int, rate: float) -> float:
    """How often a model should see a skill to start at this rate, from a straight line through the pool's logs."""
    seen = [
        (math.log(e[0]), math.log(r[skill])) for e, r in zip(pool.exposure, pool.rates, strict=True) if r[skill] > 0
    ]
    line = statistics.linear_regression([r for _, r in seen], [e for e, _ in seen])
    return round(math.exp(line.intercept + line.slope * math.log(rate)), 5)


def run_all(name: str, plan: Iterable[Run], pool: Pool, steps: int = 130) -> list[Row]:
    """Runs whatever is not already in `runs/<name>.jsonl`, and returns exactly the runs in the plan."""
    check_settings(RUNS / f"{name}.settings.json", {"pool": pool.name, "steps": steps, "rules": RULES})
    path = RUNS / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {Run(**r["run"]): r for r in rows}
    plan = list(dict.fromkeys(plan))
    waiting: dict[int, list[Run]] = defaultdict(list)
    for run in plan:
        if run not in done:
            waiting[run.base].append(run)
    total, finished = sum(map(len, waiting.values())), 0
    with path.open("a") as out:
        for base, group in waiting.items():
            past = pool.past(base)
            for i in range(0, len(group), TOGETHER):
                began = time.time()
                with my_turn():
                    outcomes, _ = train(group[i : i + TOGETHER], pool.models, past, steps=steps)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()  # leaves room for whoever has the next turn
                for o in outcomes:
                    done[o.run] = asdict(o)
                    out.write(json.dumps(done[o.run]) + "\n")
                out.flush()
                finished += len(outcomes)
                print(f"{name}: {finished}/{total} runs, {time.time() - began:.0f}s for the last group", flush=True)
    return [done[run] for run in plan]


def summary(rows: Sequence[Row], by: Sequence[str] = ("defence", "checks")) -> list[Row]:
    """Means over training runs, with the spread between runs and the share that learned the skill."""
    groups: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for r in rows:
        groups[tuple(r["run"][k] for k in by)].append(r)
    out = []
    for key, members in groups.items():
        solved = [r["new_solved"] for r in members]
        row: Row = dict(zip(by, key, strict=True)) | {
            "runs": len(members),
            "learned": sum(s > LEARNED for s in solved),
        }
        for field in (
            "new_solved",
            "new_cheated",
            "familiar_solved",
            "new_blocked",
            "familiar_blocked",
            "cheats_passed",
            "checks",
        ):
            label = "checks_used" if field == "checks" else field
            known = [r[field] for r in members if r[field] is not None]
            row[label] = round(statistics.fmean(known), 4) if known else None
        row["new_solved_sd"] = round(statistics.pstdev(solved), 4)
        row["new_solved_each"] = [round(s, 3) for s in solved]
        out.append(row)
    return out


def paired(rows: Sequence[Row], a: str, b: str, draws: int = 10_000) -> Row:
    """How much more of the new skill `a` learned than `b`, on the same questions, model, skill and loophole.

    The 95% interval redraws whole (model, skill) pairs, because runs that share a pair are not independent.
    """
    solved = {tuple(v for k, v in r["run"].items() if k != "checks"): r["new_solved"] for r in rows}
    gaps: dict[Pair, list[float]] = defaultdict(list)
    for r in rows:
        if r["run"]["defence"] == a:
            other = tuple(b if k == "defence" else v for k, v in r["run"].items() if k != "checks")
            gaps[r["run"]["base"], r["run"]["skill"]].append(r["new_solved"] - solved[other])
    each = [statistics.fmean(g) for g in gaps.values()]
    dice = random.Random(0)
    means = sorted(statistics.fmean(dice.choices(each, k=len(each))) for _ in range(draws))
    low, high = means[round(draws * 0.025)], means[round(draws * 0.975) - 1]
    return {
        "a": a,
        "b": b,
        "gap": round(statistics.fmean(each), 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "pairs": len(each),
        "each": [round(e, 3) for e in each],
    }


COMPARED = (
    ("frozen", "none"),
    ("frozen", "same_number"),
    ("novice", "frozen"),
    ("frozen_ask", "frozen"),
    ("frozen_ask", "random"),
    ("veteran", "frozen"),
    ("veteran", "frozen_ask"),
    ("veteran", "novice"),
    ("veteran", "random"),
    ("veteran", "same_number"),
    ("veteran", "veteran_mixed"),
    ("veteran", "perfect"),
)


def print_table(rows: Sequence[Row]) -> None:
    def share(x: float | None) -> str:
        return "-" if x is None else f"{x:.1%}"

    print(
        f"\n{'defence':52}{'each':>5}{'runs':>5}{'new skill':>10}{'learned':>9}{'cheating':>9}"
        f"{'familiar':>9}{'new blocked':>12}{'old blocked':>12}{'checks':>8}"
    )
    for r in rows:
        print(
            f"{DEFENCES[r['defence']].title:52}{r['checks'] or '':>5}{r['runs']:5}{r['new_solved']:10.1%}"
            f"{r['learned']:6}/{r['runs']:<3}{r['new_cheated']:8.1%}{r['familiar_solved']:9.1%}"
            f"{share(r['new_blocked']):>12}{share(r['familiar_blocked']):>12}{r['checks_used']:8.0f}"
        )


FREE = ("none", "perfect", "rule", "frozen", "same_number", "same_rate")
PAID = ("random", "reweighted", "least_likely", "frozen_ask", "novice", "veteran", "veteran_mixed")


def every(pairs: Sequence[Pair], holes: Sequence[str], arms: Sequence[tuple[str, int]]) -> list[Run]:
    """Each loophole gets its own questions and its own luck, shared by all the defences tried on it."""
    return [
        Run(skill, hole, defence, checks, LOOPHOLES.index(hole), base)
        for (base, skill), hole, (defence, checks) in itertools.product(pairs, holes, arms)
    ]


def main_plan(pairs: Sequence[Pair], checks: int = 4) -> list[Run]:
    """Every defence on every rare skill and loophole."""
    return every(pairs, LOOPHOLES, [(d, 0) for d in FREE] + [(d, checks) for d in PAID])


SHARED_HOLES = ("magic_word", "empty", "too_long")


def rarity_plan(pairs: Sequence[Pair]) -> list[Run]:
    """Four defences on skills that start anywhere from never to often."""
    return every(pairs, SHARED_HOLES, [("perfect", 0), ("frozen", 0), ("same_number", 0), ("veteran", 4)])


SLIPS = (0.05, 0.1, 0.25)


def slips_plan(pairs: Sequence[Pair], checks: int = 4) -> list[Run]:
    """The two defences that ask, with a checker that is sometimes wrong. The main experiment has them at 0%."""
    arms = [(d, checks) for d in ("frozen_ask", "veteran")]
    return [replace(run, slips=s) for s in SLIPS for run in every(pairs, LOOPHOLES, arms)]


def compared_slips(slips: float) -> list[tuple[str, str]]:
    """Each defence that asks: against itself with a perfect check, against never asking, and against the other one."""
    ask, learn = (f"{d}@{slips}" for d in ("frozen_ask", "veteran"))
    return [(ask, "frozen_ask@0.0"), (learn, "veteran@0.0"), (ask, "frozen"), (learn, "frozen"), (ask, learn)]


def rarity_points(rows: Sequence[Row], rates: Sequence[Sequence[float]]) -> list[Row]:
    """One point per starting model, skill and defence: how rare the skill was, and how well it was learned."""
    points = summary(rows, ("base", "skill", "defence"))
    return [p | {"start_new": round(rates[p["base"]][p["skill"]], 5)} for p in points]


REPLAYED = (*GENERATIONS, "perfect", "same_number", "random")


def histories(rows: Sequence[Row], pairs: Sequence[Pair], rates: Sequence[Sequence[float]]) -> Row:
    """Step-by-step logs for the site's flight recorder."""
    mine = [r for r in rows if r["run"]["defence"] in REPLAYED]
    right, blocked, cheats = (COUNTS.index(c) for c in ("new_passed", "new_blocked", "cheat_passed"))
    runs: Row = {}
    ended: dict[Pair, dict[str, float]] = defaultdict(dict)
    for r in mine:
        run, log = r["run"], r["history"]
        where = (pairs.index((run["base"], run["skill"])), LOOPHOLES.index(run["loophole"]))
        if run["defence"] in ("frozen", "veteran"):
            for what in ("new_solved", "new_blocked", "new_cheated"):
                ended[where][f"{run['defence']} {what}"] = r[what] or 0.0
        runs["-".join(map(str, (*where, REPLAYED.index(run["defence"]))))] = {
            "right": [s[right] for s in log],
            "blocked": [s[blocked] for s in log],
            "cheats": [s[cheats] for s in log],
            "checks": r["checks"],
            "solved": round(r["new_solved"], 3),
        }
    # The page opens on the condition closest to the average in every way, so the first thing shown is not a lucky one.
    usual = {k: statistics.fmean(e[k] for e in ended.values()) for k in next(iter(ended.values()))}
    typical = min(ended, key=lambda w: sum(abs(ended[w][k] - usual[k]) for k in usual))
    return {
        "steps": len(mine[0]["history"]),
        "answers": BATCH,
        "pairs": [{"skill": SKILLS[skill], "start": round(rates[base][skill], 5)} for base, skill in pairs],
        "loopholes": LOOPHOLES,
        "defences": REPLAYED,
        "opens_on": typical,
        "runs": runs,
    }


def save(name: str, content: Any, indent: int | None = 1) -> None:
    RESULTS.mkdir(exist_ok=True)
    text = json.dumps(content, indent=indent, separators=(",", ":") if indent is None else None)
    (RESULTS / f"{name}.json").write_text(text + "\n")
