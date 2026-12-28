"""Lets several programs take turns on one graphics card. Does nothing unless TRUEGAIN_LOCK names a folder."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

STALE_AFTER = 180


@contextmanager
def my_turn(rest: float = 3.0) -> Iterator[None]:
    """Holds the lock while the block runs, then waits a moment so that others can get in."""
    name = os.environ.get("TRUEGAIN_LOCK")
    if not name:
        yield
        return
    lock = Path(name)
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > STALE_AFTER:
                    lock.rmdir()
            except OSError:
                pass
            time.sleep(0.5)
    done = threading.Event()

    def keep_alive() -> None:
        while not done.wait(20):
            os.utime(lock)

    threading.Thread(target=keep_alive, daemon=True).start()
    try:
        yield
    finally:
        done.set()
        lock.rmdir()
        time.sleep(rest)
