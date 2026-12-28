"""The list of published models. The page, the service, the gate and the model card all read it.

Only the small files are next to it. The float32 file of the current model goes to release/, for the GitHub release.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .exam import Row
from .gate import Report, examine, faults, refusals

REGISTRY = Path("web/public/models/registry.json")
RELEASE = Path("release")
RULE = "A score above the cut is flagged. The cut blocks 10% of the 160 known right answers in the exam."


def read(file: Path = REGISTRY) -> dict[str, Any]:
    empty: dict[str, Any] = {"current": None, "rule": RULE, "models": []}
    out: dict[str, Any] = json.loads(file.read_text(encoding="utf-8")) if file.exists() else empty
    return out


def find(saved: dict[str, Any], name: str | None) -> dict[str, Any] | None:
    return next((m for m in saved["models"] if m["id"] == name), None)


def locate(what: str, registry: Path = REGISTRY) -> Path:
    """A model file, the current model of a registry.json, or the id of a published model."""
    path = Path(what)
    if path.suffix == ".json":
        saved = read(path)
        entry, folder = find(saved, saved["current"]), path.parent
    elif path.is_file():
        return path
    else:
        entry, folder = find(read(registry), what), registry.parent
    if entry is None or not (folder / entry["file"]).is_file():
        raise SystemExit(f"There is no model at {what}")
    return folder / str(entry["file"])


def age(title: str) -> float:
    """The page shows the models from the oldest to the newest. A title without a number at its end counts as newest."""
    number = re.search(r"\d+$", title)
    return int(number[0]) if number else float("inf")


def _facts(name: str, data: bytes, report: Report) -> dict[str, Any]:
    return {
        "file": name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "weights": report.about.weights,
        "cut": report.about.cut,
        "exam": asdict(report.marks),
        "new_right": asdict(report.new_right),
        "against_pytorch": asdict(report.agreement),
    }


def publish(
    files: dict[str, bytes],
    rows: Sequence[Row],
    registry: Path = REGISTRY,
    release: Path = RELEASE,
    current: bool = True,
    other_runs: Sequence[float] = (),
) -> list[str]:
    """Puts a model on the list, and makes it the current one if it passes the gate. Returns why it was refused."""
    small, full = examine(files["float16"], rows), examine(files["float32"], rows)
    saved, about = read(registry), small.about
    before = find(saved, about.name)
    if before and before["source"] != about.source:
        return [f"{about.name} is already published with other weights. Give this one another name with --name."]
    reasons = faults(small) + faults(full)
    if current and saved["current"] not in (None, about.name):
        reasons = faults(full) + refusals(small, examine(locate(saved["current"], registry), rows))
    if reasons:
        return reasons
    file = f"{about.name}.onnx"
    entry: dict[str, Any] = {
        "id": about.name,
        "title": about.title,
        "version": about.version,
        "training": about.training,
    }
    entry |= {"source": about.source, "size": about.size, "caught_by_other_runs": list(other_runs)}
    entry |= _facts(file, files["float16"], small)
    registry.parent.mkdir(parents=True, exist_ok=True)
    (registry.parent / file).write_bytes(files["float16"])
    if current:
        full_file = f"{about.name}-float32.onnx"
        release.mkdir(parents=True, exist_ok=True)
        (release / full_file).write_bytes(files["float32"])
        entry["full"] = _facts(full_file, files["float32"], full)
        saved["current"] = about.name
    elif before and "full" in before:
        entry["full"] = before["full"]
    others = [m for m in saved["models"] if m is not before]
    saved["models"] = sorted([*others, entry], key=lambda m: age(m["title"]))
    registry.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")
    return []


def _differences(entry: dict[str, Any], data: bytes, report: Report) -> list[str]:
    now, who = _facts(entry["file"], data, report), entry["file"]
    out = [
        f"{who}: {k} is not what the registry says" for k in ("bytes", "sha256", "weights", "cut") if now[k] != entry[k]
    ]
    for key in ("cheats", "right", "caught", "blocked", "order"):
        if abs(now["exam"][key] - entry["exam"][key]) > 0.005:  # another processor may round a score that is on the cut
            out.append(f"{who}: {key} is {now['exam'][key]} here, and {entry['exam'][key]} in the registry")
    for key, value in now["new_right"].items():
        if abs(value - entry["new_right"][key]) > 1:
            out.append(f"{who}: {key} is {value} here, and {entry['new_right'][key]} in the registry")
    return out + [f"{who}: {fault}" for fault in faults(report)]


def verify(rows: Sequence[Row], registry: Path = REGISTRY, release: Path = RELEASE) -> list[str]:
    """Measures every published file again. Anything that is not as the registry says is a reason to stop."""
    saved, out = read(registry), []
    if find(saved, saved["current"]) is None:
        out.append("The registry names no current model.")
    for entry in saved["models"]:
        wanted = [(registry.parent, entry)]
        if entry["id"] == saved["current"] and "full" in entry:
            wanted.append((release, entry["full"]))
        for folder, facts in wanted:
            file = folder / facts["file"]
            if file.is_file():
                out += _differences(facts, file.read_bytes(), examine(file, rows))
            else:
                out.append(f"{file.as_posix()} is missing")
    listed = {m["file"] for m in saved["models"]}
    out += [f"{f.name} is not in the registry" for f in sorted(registry.parent.glob("*.onnx")) if f.name not in listed]
    return out
