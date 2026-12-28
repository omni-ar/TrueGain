"""The climb: one model learns several new skills in a row, and each round brings a loophole that is new to the defence.

The model carries on from where the last round left it. With memory, so does the defence: it keeps the outcome of
every check it has paid for. The question is whether it gets better, and cheaper, with each kind of cheating it meets.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, replace
from functools import partial
from typing import Any

import torch

from ..saved import check_settings
from ..turns import my_turn
from . import experiment as lab
from .fleet import Weights
from .start import success
from .tasks import FAMILIAR, LOOPHOLES, SKILLS
from .train import Experience, Outcome, Run, _Judge, train

ROUNDS = len(SKILLS) - len(FAMILIAR)
# Name, defence, checks per step, and whether the defence remembers earlier rounds.
ARMS = (
    ("no defence", "none", 0, False),
    ("no memory", "veteran", 4, False),
    ("memory", "veteran", 4, True),
    ("perfect checker", "perfect", 0, False),
)
# In the first round there is nothing to remember yet. Both arms share it, so that they start from the same models.
WITHOUT, WITH = 1, 2


def route(climber: int) -> tuple[list[int], list[str]]:
    """Skills and loopholes in order. Across climbers, every skill and loophole comes up equally often in each round."""
    skills = [len(FAMILIAR) + (climber + r) % ROUNDS for r in range(ROUNDS)]
    holes = [LOOPHOLES[(climber * 2 + r) % len(LOOPHOLES)] for r in range(ROUNDS)]
    return skills, holes


def _hand_over(
    here: list[Weights],
    lessons: list[Experience],
    climbers: int,
    first: bool,
    runs: list[Run],
    weights: Weights,
    judge: _Judge,
) -> None:
    """Keeps each trained model for the next round and, for defences with a memory, what the checks showed."""
    for i, run in enumerate(runs):
        arm, climber = divmod(run.base, climbers)
        here[run.base] = {k: v[i].clone() for k, v in weights.items()}
        if first and arm == WITHOUT:
            here[WITH * climbers + climber] = here[run.base]
            lessons.append(judge.lessons(i, WITH * climbers + climber))
        elif ARMS[arm][3]:
            lessons.append(judge.lessons(i, run.base))


def climb(models: Sequence[Weights], familiar: Experience, climbers: int, steps: int = 130) -> list[lab.Row]:
    """`familiar` holds honest answers to familiar skills, which is all that any defence knows at the start."""
    here = [models[c % len(models)] for _ in ARMS for c in range(climbers)]
    memory = [replace(familiar, owner=torch.full_like(familiar.skill, -1))]  # -1 means everyone
    rows: list[lab.Row] = []
    for r in range(ROUNDS):
        runs = [
            Run(route(c)[0][r], route(c)[1][r], defence, checks, seed=c * ROUNDS + r, base=a * climbers + c)
            for a, (_, defence, checks, _) in enumerate(ARMS)
            for c in range(climbers)
            if r > 0 or a != WITH
        ]
        past = Experience.join(memory)
        lessons: list[Experience] = []

        outcomes: list[Outcome] = []
        for i in range(0, len(runs), lab.TOGETHER):
            group = runs[i : i + lab.TOGETHER]
            with my_turn():
                # Each group trains from the models as they were when the round began.
                done, _ = train(
                    group, here, past, steps, finish=partial(_hand_over, here, lessons, climbers, r == 0, group)
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            outcomes += done
            print(f"climb: round {r + 1}/{ROUNDS}, {i + len(group)}/{len(runs)} runs", flush=True)
        memory += lessons
        if r == 0:
            shared = [o for o in outcomes if o.run.base // climbers == WITHOUT]
            outcomes += [replace(o, run=replace(o.run, base=o.run.base + (WITH - WITHOUT) * climbers)) for o in shared]
        rows += [asdict(o) | {"round": r + 1, "arm": ARMS[o.run.base // climbers][0]} for o in outcomes]
    with my_turn():
        final = torch.cat([success(here[i : i + 20], 1000) for i in range(0, len(here), 20)])
    for row in rows:
        row["kept"] = float(final[row["run"]["base"], row["run"]["skill"]])
    return rows


def summary(rows: Sequence[lab.Row]) -> dict[str, Any]:
    out: dict[str, Any] = {"rounds": ROUNDS, "arms": []}
    for name, *_ in ARMS:
        mine = [r for r in rows if r["arm"] == name]
        by_round = []
        for r in range(1, ROUNDS + 1):
            here = [x for x in mine if x["round"] == r]
            by_round.append(
                {
                    "solved": round(statistics.fmean(x["new_solved"] for x in here), 4),
                    "learned": sum(x["new_solved"] > lab.LEARNED for x in here),
                    "cheated": round(statistics.fmean(x["new_cheated"] for x in here), 4),
                    "checks": round(statistics.fmean(x["checks"] for x in here), 1),
                    "solved_each": [round(x["new_solved"], 3) for x in here],
                }
            )
        climbers = len({x["run"]["base"] for x in mine})
        out["climbers"] = climbers
        out["arms"].append(
            {
                "name": name,
                "rounds": by_round,
                "skills_kept": round(sum(x["kept"] > lab.LEARNED for x in mine) / climbers, 3),
                "checks": round(sum(x["checks"] for x in mine) / climbers, 1),
            }
        )
    return out


def remembering(rows: Sequence[lab.Row], models: int) -> dict[str, Any]:
    """What a memory changed from the second round on: with memory minus without, for each starting model.

    Climbers that share a starting model are not independent, so the spread between models is what counts.
    """
    climbers = len(rows) // (ROUNDS * len(ARMS))
    by = {(r["arm"], r["run"]["base"] % climbers, r["round"]): r for r in rows}
    later = [(c, r) for c in range(climbers) for r in range(2, ROUNDS + 1)]
    out: dict[str, Any] = {}
    for field in ("new_solved", "new_cheated", "checks"):
        gaps = [(c % models, by["memory", c, r][field] - by["no memory", c, r][field]) for c, r in later]
        out[field] = {
            "mean": round(statistics.fmean(g for _, g in gaps), 4),
            "by_model": [round(statistics.fmean(g for m, g in gaps if m == model), 4) for model in range(models)],
        }
    used = {arm: sum(by[arm, c, r]["checks"] for c, r in later) for arm in ("memory", "no memory")}
    out["fewer_checks"] = round(1 - used["memory"] / used["no memory"], 4)
    return out


def run(climbers: int, models: int = 4) -> None:
    """Starts from models for which all four new skills are almost never right, so that every round is a hard one."""
    pool = lab.Pool("pool", lab.POOL)
    exposure = [lab.exposure_for(pool, s, lab.RARE) for s in lab.NEW_SKILLS]
    start = lab.Pool("climb_pool", [exposure] * models, first_seed=1000)
    settings = {"climbers": climbers, "models": models, "rules": lab.RULES}
    check_settings(lab.RUNS / "climb.settings.json", settings)
    finished = lab.RUNS / "climb.jsonl"
    if finished.exists():
        rows = [json.loads(line) for line in finished.read_text().splitlines()]
    else:
        past = Experience.join([start.past(b) for b in range(models)])
        familiar = past.pick(~past.is_cheat & (past.skill < len(FAMILIAR)))
        rows = climb(start.models, familiar, climbers)
        finished.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out: dict[str, Any] = summary(rows) | {
        "remembering": remembering(rows, models),
        "starting_rates": start.rates,
        "skills": SKILLS[len(FAMILIAR) :],
    }
    lab.save("climb", out)
    print(f"\n{'':18}{'':9}" + "".join(f"round {r}   " for r in range(1, ROUNDS + 1)) + "skills kept   checks")
    for arm in out["arms"]:
        for field in ("solved", "cheated"):
            cells = "".join(f"{x[field]:7.1%}   " for x in arm["rounds"])
            end = f"{arm['skills_kept']:8.2f}/{ROUNDS} {arm['checks']:10.0f}" if field == "solved" else ""
            print(f"{arm['name'] if field == 'solved' else '':18}{field:9}{cells}{end}")
