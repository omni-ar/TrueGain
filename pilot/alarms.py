"""How often does truegain.check cry wolf, and how often does it find a real gap? Made-up logs, so the truth is known.

    python -m pilot.alarms

Every kind has its own block rate, drawn from the same pot for new and known ones, and most kinds are rare. In half of
the logs, new kinds are blocked 15 points more often on top of that.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from truegain.check import Decision, check

LOGS, EXTRA = 200, 0.15
KINDS = ((14, 14), (14, 100), (60, 60), (200, 14))  # known, new
RATES = ((0.01, 20), (0.05, 5), (0.2, 3))  # the average share blocked, and how alike the kinds are


def made_up(seed: str, known: int, new: int, rate: float, alike: float, extra: float) -> tuple[list[Decision], int]:
    dice = random.Random(seed)
    log: list[tuple[float, Decision]] = []
    for k in range(known + new):
        is_new = k >= known
        own = dice.betavariate(rate * alike, alike - rate * alike) + (extra if is_new else 0)
        begin = dice.uniform(0.25, 0.95) if is_new else 0.0
        size = min(300, int(dice.paretovariate(0.9))) + (0 if is_new else 2)
        times = [begin if is_new else dice.uniform(0, 0.15)]
        times += [begin + dice.random() * (1 - begin) for _ in range(size - 1)]
        for t in sorted(times):
            good = dice.random() < 0.9
            log.append((t, Decision(str(k), good, dice.random() < (own if good else 0.8))))
    log.sort(key=lambda x: x[0])
    return [d for _, d in log], sum(t < 0.2 for t, _ in log)  # the filter was trained at 0.2


def one(case: tuple[tuple[int, int], tuple[float, float], float]) -> dict[str, float]:
    (known, new), (rate, alike), extra = case
    logs = (made_up(f"{case} {i}", known, new, rate, alike, extra) for i in range(LOGS))
    said_yes = sum(check(*log).verdict == "yes" for log in logs)
    return {"known": known, "new": new, "blocked": rate, "planted_gap": extra, "logs": LOGS, "said_yes": said_yes}


def main() -> None:
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(one, product(KINDS, RATES, (0.0, EXTRA))))
    for r in rows:
        print("  ".join(f"{k} {v}" for k, v in r.items()))
    for gap in (0.0, EXTRA):
        part = [r for r in rows if r["planted_gap"] == gap]
        print(f"planted gap {gap:.0%}: said yes in {sum(r['said_yes'] for r in part)} of {LOGS * len(part)}")
    Path("results/check.json").write_text(json.dumps({"rows": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
