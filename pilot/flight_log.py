"""Keeps the step-by-step record of finished runs on a real language model, small enough for the page and for git.

    python pilot/flight_log.py RUNS.jsonl results/real-minicpm5-1b-rare.json

Every step is one row of counts, out of 256 answers: familiar right answers rewarded and blocked, right answers to the
new skill rewarded and blocked, cheats rewarded and blocked, and wrong answers, which the weak test already refuses. For
`random`, "rewarded" only means that the answer was not blocked: there, an answer counts only if it was checked.
"""

import json
import sys
from pathlib import Path
from typing import Any


def record(line: str) -> dict[str, Any]:
    run = json.loads(line)
    setup = run["setup"]
    steps = [row[:7] for row in run["history"]]
    if len(steps) != setup["steps"] or any(sum(s) != setup["questions"] * setup["tries"] for s in steps):
        raise SystemExit(f"This run is not whole: {setup}")
    named = {k: setup[k] for k in ("skill", "loophole", "defence", "seed")}
    ends = {k: round(run[k], 4) for k in ("start_new", "new_solved", "new_cheated")}
    return named | ends | {"checks": sum(row[7] for row in run["history"]), "steps": steps}


def main(source: Path, target: Path) -> None:
    runs = [record(line) for line in source.read_text(encoding="utf-8").splitlines()]
    target.write_text(json.dumps({"model": json.loads(source.open().readline())["model"], "runs": runs}) + "\n")
    print(target, len(runs), "runs", target.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
