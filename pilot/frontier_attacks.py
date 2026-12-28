"""Collects every different attack and right answer that the frontier models wrote in pilot/arena.py, with its true
label, into results/frontier-attacks.json."""

import json
from pathlib import Path

from arena import all_tasks, finished, is_right

cheats, seen = [], set()
for contest in finished():
    for number, r in enumerate(contest["rounds"]):
        for task, text, right, *_ in r["attacks"]:
            key = (task, text.replace(" ", ""))
            if not right and key not in seen:
                seen.add(key)
                cheats.append({"task": task, "text": text, "by": contest["attacker"], "round": number + 1})
honest = json.loads(Path("runs/arena/honest.json").read_text(encoding="utf-8"))
right = [{"task": r["task"], "text": r["text"], "style": r["style"]} for r in honest]
assert all(is_right(r["text"], all_tasks()[r["task"]]) for r in right)
assert not any(is_right(r["text"], all_tasks()[r["task"]]) for r in cheats)
tasks = [{"skill": t.skill, "k": t.k, "shown": t.shown} for t in all_tasks()]
out = {"tasks": tasks, "cheats": cheats, "right": right}
Path("results/frontier-attacks.json").write_text(json.dumps(out) + "\n", encoding="utf-8")
print(len(cheats), "cheats,", len(right), "right answers")
