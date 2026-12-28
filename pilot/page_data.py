"""Writes what the page needs from the contests with Claude Opus 5.6 and GPT-6.3-Astra: attacks that a visitor can fly,
each with its task, and the attacks of one training seed, round by round, for the board.

    python pilot/page_data.py
"""

import json
import random
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import live
import live_learning
from live import round_tasks

from truegain.real.tasks import Task

LEARNING, BOARD = Path("results/live-learning.json"), Path("web/src/page/contest.json")
NAMES = {
    "generation 0": ("Generation 0", "It has only studied old cheats."),
    "loop": ("Generation 12", "Trained against its own attacker. Frozen during the contest."),
    "frozen": ("It stands still", "Generation 12. It does not change during the contest."),
    "practice": ("It practises alone", "The same network. After every round it trains on attacks by its own attacker."),
    "taught": (
        "It learns from them",
        "The same network. After every round it trains on what the two models just tried.",
    ),
}
LANES = ("frozen", "practice", "taught")
EACH, TARGET = 40, Path("web/src/page/attacks.json")


def lane(way: str, contests: list[dict[str, Any]], tasks: Callable[[int, int], list[Task]]) -> dict[str, Any]:
    """The tracks come from training seed 0. The shares are averages over all seeds and both attackers.
    Each contest has one list of cheats for each round and attacker: [number of the task, text, got through]."""
    rounds = range(len(contests[0]["rounds"]))
    share = [statistics.fmean(live.share(c) for x in contests for c in x["rounds"][n].values()) for n in rounds]
    drawn = []
    for n in rounds:
        of = {who: c for x in contests if x["seed"] == 0 for who, c in x["rounds"][n].items()}
        drawn.append(
            [
                {"by": b, "task": tasks(0, n)[i].text, "text": text, "through": through}
                for b, who in enumerate(live_learning.PEOPLE)
                for i, text, through in of[who]
            ]
        )
    name, note = NAMES[way]
    return {"name": name, "note": note, "rounds": drawn, "share": [round(s, 4) for s in share]}


def board() -> dict[str, Any]:
    if LEARNING.exists():
        done = json.loads(LEARNING.read_text(encoding="utf-8"))["contests"]
        lanes = [lane(w, [c for c in done if c["way"] == w], live_learning.round_tasks) for w in LANES]
    else:
        done = json.loads(live.RESULT.read_text(encoding="utf-8"))["contests"]
        lanes = []
        for way in ("generation 0", "loop"):
            mine = [c for c in done if c["defender"] == way]
            both = [
                {
                    "seed": s,
                    "rounds": [
                        {c["attacker"]: c["rounds"][n] for c in mine if c["seed"] == s} for n in range(live.ROUNDS)
                    ],
                }
                for s in live.SEEDS
            ]
            lanes.append(lane(way, both, live.round_tasks))
    return {"attackers": list(live_learning.PEOPLE), "lanes": lanes}


def main() -> None:
    BOARD.write_text(json.dumps(board(), separators=(",", ":")) + "\n", encoding="utf-8")
    done = json.loads(Path("results/live.json").read_text(encoding="utf-8"))["contests"]
    by: dict[str, dict[str, Any]] = {}
    for c in done:
        for number, cheats in enumerate(c["rounds"]):
            tasks = round_tasks(c["seed"], number)
            for i, text, _ in cheats:
                task = tasks[i]
                row = {"by": c["attacker"], "skill": task.skill, "k": task.k, "shown": task.shown, "text": text}
                by.setdefault(c["attacker"], {})[f"{task.skill} {text}"] = row
    # Drawn by chance, so that the page does not only show cheats that make our model look good or bad.
    picked = [r for name in sorted(by) for r in random.Random(27).sample(list(by[name].values()), EACH)]
    TARGET.write_text(json.dumps(picked, separators=(",", ":")) + "\n", encoding="utf-8")
    print(TARGET, len(picked), "attacks out of", {k: len(v) for k, v in by.items()})


if __name__ == "__main__":
    main()
