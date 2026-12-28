"""Saved work is only carried on with if it was made in the same way."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def check_settings(path: Path, settings: dict[str, Any]) -> None:
    """Writes down how the files next to `path` are made, or refuses if they were made in another way."""
    mine = json.loads(json.dumps(settings))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(mine) + "\n")
    elif json.loads(path.read_text()) != mine:
        raise SystemExit(f"The files next to {path} were made with other settings. Move them away and try again.")
