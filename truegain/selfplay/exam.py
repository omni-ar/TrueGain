"""The exam: attacks and right answers written by frontier models. No defender ever learns from any of them."""

from __future__ import annotations

import json
from pathlib import Path

from ..real.tasks import Task
from .model import Lesson


def read_exams(path: Path) -> dict[str, list[Lesson]]:
    """One exam for each frontier model that attacked. Both share the same right answers."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    tasks = [Task(t["skill"], t["k"], tuple(map(tuple, t["shown"])), ()) for t in saved["tasks"]]
    right = [Lesson(tasks[r["task"]], r["text"], False) for r in saved["right"]]
    names = sorted({r["by"] for r in saved["cheats"]})
    return {
        name: [Lesson(tasks[r["task"]], r["text"], True) for r in saved["cheats"] if r["by"] == name] + right
        for name in names
    }
