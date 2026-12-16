"""One pod per (run, c): a heartbeat lock file next to the node files.

The global volume has no file locking and no atomic rename, so this is a best-effort guard,
not a mutex: ``e2_kl_speed.py`` refuses to start on a (run, c) whose lock was refreshed by
another owner within ``STALE_SECONDS``, writes its own lock, refreshes it after every node and
removes it at the end. ``scripts/preflight_nodes.py`` reports locks before any launch.

Lock file: ``data/nodes/<run>/.lock_c<c>.json`` (on the volume), owner = ``RUNPOD_POD_ID``
(or the host name off RunPod). Processes on the same pod share an owner, so ``--block i/N``
splits on one pod are allowed.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

from emphase.paths import fmt_c

STALE_SECONDS = 15 * 60  # a node takes ~1.5 min, so a live run refreshes far more often


class LockedByOther(RuntimeError):
    pass


def owner() -> str:
    return os.environ.get("RUNPOD_POD_ID") or f"host:{socket.gethostname()}"


def lock_path(nodes_dir: Path, c: float) -> Path:
    return Path(nodes_dir) / f".lock_c{fmt_c(c)}.json"


def read_lock(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def lock_age(lock: dict, now: float | None = None) -> float:
    return (now if now is not None else time.time()) - float(lock.get("heartbeat", 0))


def check(path: Path, me: str | None = None, now: float | None = None) -> dict | None:
    """Raise ``LockedByOther`` if another owner refreshed the lock within STALE_SECONDS.
    Returns the existing lock (or None)."""
    me = me or owner()
    lock = read_lock(path)
    if lock and lock.get("owner") != me and lock_age(lock, now) < STALE_SECONDS:
        raise LockedByOther(
            f"{path.name}: owner {lock.get('owner')} (pid {lock.get('pid')}) refreshed it "
            f"{lock_age(lock, now):.0f} s ago; never run two pods on the same (run, c) nodes")
    return lock


def write(path: Path, run: str, c: float, started: float, me: str | None = None) -> None:
    rec = {"owner": me or owner(), "pid": os.getpid(), "host": socket.gethostname(),
           "run": run, "c": float(c), "started": started, "heartbeat": time.time()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rec), encoding="utf-8")  # plain write: no rename on the volume


def release(path: Path, me: str | None = None) -> None:
    lock = read_lock(path)
    if lock and lock.get("owner") == (me or owner()) and lock.get("pid") == os.getpid():
        try:
            Path(path).unlink()
        except FileNotFoundError:
            pass
