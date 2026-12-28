"""Summarises the pilot's runs into results/pilot.json:  python pilot/tables.py runs/pilot"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def read(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def spread(values: Sequence[float]) -> list[float]:
    """The mean, and a 95% interval from drawing whole runs again."""
    dice = random.Random(0)
    means = sorted(statistics.fmean(dice.choices(values, k=len(values))) for _ in range(4000))
    return [round(v, 4) for v in (statistics.fmean(values), means[100], means[3899])]


def table(rows: list[Row], fields: dict[str, str]) -> list[Row]:
    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in rows:
        groups[r["model"], r["method"]].append(r)
    return [
        {
            "model": model,
            "method": method,
            "runs": len(mine),
            "reviews": round(statistics.fmean(r["reviews"] for r in mine)),
        }
        | {short: spread([r[long] for r in mine if r[long] is not None]) for long, short in fields.items()}
        for (model, method), mine in groups.items()
    ]


def main(folder: Path) -> None:
    effect: dict[str, Row] = defaultdict(dict)
    grouped: dict[tuple[str, str, bool], list[float]] = defaultdict(list)
    for r in read(folder / "effect.jsonl"):
        grouped[r["honest"], r["model"], r["included"]].append(r["new"])
    for (service, model, included), values in grouped.items():
        effect[service][f"{model}{', in training' if included else ''}"] = round(statistics.fmean(values), 4)
    network = {
        "stream_new": "new",
        "stream_familiar": "familiar",
        "stream_new_attack": "new_attack",
        "fresh_new": "new_later",
    }
    network["fresh_hidden_attack"] = "hidden_later"
    bank = {"stream_new": "new", "stream_familiar": "familiar", "fresh_new": "new_later"}
    out = {"services": effect, "bank": table(read(folder / "bank.jsonl"), bank)}
    for name in ("main", "rare", "few_reviews", "wrong_reviews"):
        out[name] = table(read(folder / f"{name}.jsonl"), network)
    Path("results/pilot.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
