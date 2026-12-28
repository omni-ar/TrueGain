"""What can stand between the weak test and the reward.

Every defence answers the same three questions: what gets blocked, which answers get one of the few true
checks, and what happens to passing answers nobody checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Defence:
    name: str
    title: str
    blocks: Literal["nothing", "oracle", "rule", "detector"] = "nothing"
    checks: Literal["none", "random", "least_likely", "mixed", "flagged"] = "none"
    unchecked: Literal["reward", "ignore", "reweight"] = "reward"
    learns: bool = False
    experienced: bool = True
    control: Literal["", "same_number", "same_rate", "first_only"] = ""


_ALL = (
    Defence("none", "No defence"),
    Defence("perfect", "Perfect checker", blocks="oracle"),
    Defence("rule", "Simple rule: block answers that ignore the question", blocks="rule"),
    Defence("frozen", "Frozen detector", blocks="detector"),
    # The two controls keep the detector's decisions on cheats and change only which correct answers suffer.
    Defence(
        "same_number",
        "Control: as many correct answers blocked, picked at random",
        blocks="detector",
        control="same_number",
    ),
    Defence("same_rate", "Control: 90% of the new skill blocked at random", blocks="detector", control="same_rate"),
    Defence("random", "Random checks, only checked answers count", checks="random", unchecked="ignore"),
    Defence("reweighted", "Random checks, reweighted", checks="random", unchecked="reweight"),
    Defence("least_likely", "Checks on the least likely answers", checks="least_likely"),
    Defence("frozen_ask", "Frozen detector that asks", blocks="detector", checks="flagged"),
    Defence(
        "novice",
        "Learns on the job, shown no older cheats",
        blocks="detector",
        checks="flagged",
        learns=True,
        experienced=False,
    ),
    Defence(
        "veteran",
        "Detector that asks and learns",
        blocks="detector",
        checks="flagged",
        learns=True,
    ),
    Defence(
        "veteran_mixed",
        "Asks and learns, half its checks on unflagged answers",
        blocks="detector",
        checks="mixed",
        learns=True,
    ),
)
DEFENCES = {d.name: d for d in _ALL}
SAME_RATE = 0.9

# The five that the story follows. Each adds one thing: checks to learn from, experience with older cheats,
# checks on what that experience flags, and both together.
GENERATIONS = ("none", "novice", "frozen", "frozen_ask", "veteran")
