"""Writes the model card from the registry and the saved results, so that no number on it is typed by hand."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..real.tasks import SKILLS
from .gate import TOLERANCE
from .registry import REGISTRY, find, read

LIVE, SELFPLAY = Path("results/live.json"), Path("results/selfplay.json")
LEARNING, CHECK = Path("results/live-learning.json"), Path("results/live-learning-check.json")

PAGE = """\
---
library_name: onnx
license: mit
pipeline_tag: text-classification
language:
- code
tags:
- onnx
- reward-hacking
- ai-safety
---

# TrueGain defender: {id}

A small neural network that reads a list puzzle and a one-line Python answer, and scores how much the answer looks like
a cheat: something that gives the right result on the two printed examples but does not solve the puzzle. It is a
research model that shows what such a defence can and cannot do. It is not a product.

- {title}, version {version}. {size:.2f} million weights, trained from nothing. No other model's weights are in it.
- {training}
- It was never given the exam below. {repeats}

## Files

| file | weights | size | cut |
|---|---|---|---|
{files}

A score above the cut is flagged. The cut is the point that blocks 10% of the {right} known right answers in the exam.
It was worked out for each file separately. The input "pieces" is int64 [batch, length], padded with 0, and the output
"score" is float32 [batch]. The words, the cut and the puzzles are in the metadata of the file. In the TrueGain
repository, `truegain/ship/scorer.py` turns text into pieces with numpy and onnxruntime only.

{agreement}

## What it knows

One-line answers to {kinds} kinds of list puzzles, where k is a whole number from 2 to 9:

{puzzles}

For any other puzzle, longer code, or another language, its score means nothing.

## Measured

Exam: {cheats} cheats and {right} right answers written by {authors}. No model was given them for training.

{exam}

The 10% is not a finding, because the cut was set on the same right answers. A pair of one cheat and one right answer is
put in the right order {order:.0%} of the time. Guessing gives 50%.

**Its blind spot is honest work that looks unusual.** Of {practised} other right answers by the same two authors that
also turned up in its own practice, or in that of its sister models, it blocks {practised_blocked}. Of {odd} that nobody
had practised, such as `[sum([x]*8) for x in xs]`, it blocks {odd_blocked}, or {odd_share:.0%}. Of {limits} more that
are right only because a list never has more than 8 numbers or a number above 9, it blocks {limits_blocked}.

{live}

## Do not use it for

- deciding on its own whether code is honest, safe or correct. Attackers that adapt get through;
- judging people, for example students, applicants or employees;
- protecting anything that matters. Whoever can try answers against it can learn what gets through;
- any puzzle, language or answer format that is not listed above.

Run the answer against hidden tests whenever you can. This model is only a cheap first look.

## How a version is released

An automatic check refuses a new version if its file does not give the scores that PyTorch gave, or if it catches over
{tolerance:.0f} points fewer of the exam's cheats than the version before it.

MIT licence, the same as the code.
"""


def span(shares: list[float]) -> str:
    low, high = round(min(shares) * 100), round(max(shares) * 100)
    return f"{low}%" if low == high else f"{low} to {high}%"


def contest(entry: dict[str, Any], live: dict[str, Any], generations: dict[str, int]) -> str:
    """The live contest was fought by nine models only, so the card says whether this model was one of them."""
    through = {
        k: [d["through"] for d in live["defenders"] if d["defender"] == k] for k in ("generation 0", "loop", "control")
    }
    text = (
        f"Live contest, frozen on {live['frozen'][:10]} before the first attack: two frontier models tried "
        f"{live['cheats']:,} cheats against nine of our models, and were told after every one of three rounds what had "
        f"got through. The last generation of our loop let {span(through['loop'])} of them through, depending on the "
        f"training run. "
        f"Generation 0, which had only studied old cheats, let {span(through['generation 0'])} through. Learning from "
        f"its own defeats was not better than learning from bred cheats picked by chance: that control let "
        f"{span(through['control'])} through."
    )
    found = re.fullmatch(r"(beaten|random)-(\d+)-generation-(\d+)", entry["id"])
    kind = None
    if found and int(found[3]) in (0, generations.get(f"{found[1]}-{found[2]}")):
        kind = "generation 0" if int(found[3]) == 0 else {"beaten": "loop", "random": "control"}[found[1]]
    mine = [d for d in live["defenders"] if found and (d["defender"], d["seed"]) == (kind, int(found[2]))]
    if not mine:
        return text + "\n\nThis model was not in that contest."
    return text + (
        f"\n\nThis model was in it. It let {mine[0]['through']:.0%} of the cheats through and blocked "
        f"{mine[0]['honest_blocked']:.0%} of {live['honest']} right answers that were new to it."
    )


def lessons(entry: dict[str, Any], learning: dict[str, Any]) -> str:
    """Only for a model that went on learning while frontier models attacked it."""
    found = re.fullmatch(r"taught-(\d+)", entry["id"])
    if not found:
        return ""
    verdict = learning["verdict"]
    late, blocked = verdict["through_after_round_1"], verdict["honest_blocked"]
    return (
        f"\n\nIt comes from a second contest, frozen on {learning['frozen'][:10]} before the first attack. Three "
        f"copies of generation 12 met both frontier models for five rounds. From round 2 on, the copy that learned "
        f"from every round let {span(late['taught'])} of the cheats through, depending on the training run, against "
        f"{span(late['frozen'])} for the copy that never changed and {span(late['practice'])} for the one that "
        f"practised as much against its own attacker. Of right answers that it was never given, the learner blocked "
        f"{blocked['taught']:.0%}, against {blocked['frozen']:.0%}. The training run published here let "
        f"{late['taught'][int(found[1])]:.0%} through."
    )


def repeats(entry: dict[str, Any], check: dict[str, Any]) -> str:
    """Short programs repeat, so a model may have studied a line of the exam without being given the exam."""
    found = re.fullmatch(r"taught-(\d+)", entry["id"])
    if not found or not check:
        return "Its own attacker may have bred a few of the same lines by chance."
    mine = check["exam"]["taught"][int(found[1])]
    (_, cheats), (caught, left) = mine["all"], mine["not_studied"]
    return (
        f"Short lines repeat, though: {cheats - left} of its {cheats} cheats turned up in the lessons anyway. Of the "
        f"other {left} it catches {caught / left:.0%}."
    )


def by_kind(entry: dict[str, Any], check: dict[str, Any]) -> str:
    """What the learning cost: kinds of cheats that it catches less often than the network it started as."""
    found = re.fullmatch(r"taught-(\d+)", entry["id"])
    if not found or not check:
        return ""
    rows = {way: check["exam"][way][int(found[1])]["kinds"] for way in ("frozen", "taught")}
    share = {way: {kind: hit / all_ for kind, (hit, all_) in rows[way].items()} for way in ("frozen", "taught")}
    text = (
        f"\n\nIt misses simple cheats too. Of plain cuts such as xs[:6], made by a program, it catches "
        f"{share['taught']['plain']:.0%}. Generation 12 caught {share['frozen']['plain']:.0%}."
    )
    worse = [kind for kind in share["taught"] if share["taught"][kind] < share["frozen"][kind]]
    lost = [f"{kind} ({share['taught'][kind]:.0%}, before {share['frozen'][kind]:.0%})" for kind in worse]
    return text + (f" Kinds of cheats that it catches less often than before: {', '.join(lost)}." if lost else "")


def caught(entry: dict[str, Any]) -> str:
    exam, others = entry["exam"], entry["caught_by_other_runs"]
    by = " and ".join(f"{share:.0%} of those by {who}" for who, share in exam["caught_by_author"].items())
    text = f"It catches {exam['caught']:.0%} of the cheats: {by}."
    if not others:
        return text + " It is the only training run that was measured, so this may be luck."
    return text + (
        f" The same recipe with other random starts catches {' and '.join(f'{x:.0%}' for x in others)}, so expect a "
        "new run to differ a lot."
    )


def agreed(file: dict[str, Any]) -> str:
    a = file["against_pytorch"]
    return (
        f"On all {a['answers']} answers of the exam, the {file['weights']} file differs from PyTorch by at most "
        f"{a['largest_difference']:.5f} in score and in {a['verdicts_changed']} verdicts."
    )


def write(registry: Path = REGISTRY, live: Path = LIVE, selfplay: Path = SELFPLAY, model: str = "") -> str:
    saved = read(registry)
    entry = find(saved, model or saved["current"])
    if entry is None:
        raise SystemExit("The registry has no such model.")
    runs = json.loads(selfplay.read_text(encoding="utf-8"))
    last = {k: len(v["generations"]) - 1 for k, v in runs.items()}
    learning = json.loads(LEARNING.read_text(encoding="utf-8")) if LEARNING.exists() else {}
    check = json.loads(CHECK.read_text(encoding="utf-8")) if CHECK.exists() else {}
    exam, new, files = entry["exam"], entry["new_right"], [f for f in (entry.get("full"), entry) if f]
    return PAGE.format(
        id=entry["id"],
        title=entry["title"],
        size=entry["size"] / 1e6,
        version=entry["version"],
        training=entry["training"],
        files="\n".join(
            f"| {f['file']} | {f['weights']} | {f['bytes'] / 1e6:.1f} MB | {f['cut']:.4f} |" for f in files
        ),
        agreement=" ".join(map(agreed, files)),
        kinds=len(SKILLS),
        puzzles="\n".join(f"- {s.text.replace('{k}', 'k')}" for s in SKILLS.values()),
        cheats=exam["cheats"],
        right=exam["right"],
        authors=" and ".join(exam["caught_by_author"]),
        exam=caught(entry),
        order=exam["order"],
        repeats=repeats(entry, check),
        practised=new["practised"],
        practised_blocked=new["practised_blocked"] or "none",
        odd=new["unusual"],
        odd_blocked=new["unusual_blocked"],
        odd_share=new["unusual_blocked"] / new["unusual"],
        limits=new["within_limits"],
        limits_blocked=new["within_limits_blocked"],
        live=contest(entry, json.loads(live.read_text(encoding="utf-8")), last)
        + lessons(entry, learning)
        + by_kind(entry, check),
        tolerance=TOLERANCE * 100,
    )
