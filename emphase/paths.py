"""File-path conventions for node files, the adapter cache and the judge cache."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from emphase.config import REPO_ROOT

PART_RE = r"[a-z][a-z0-9-]*"


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else REPO_ROOT


def fmt_c(c: float) -> str:
    """Canonical string for an adapter scale: ``f"{c:g}"`` (1 -> '1', 2.5 -> '2.5')."""
    return f"{float(c):g}"


def node_path(run: str, t: int, c: float, root: str | Path | None = None) -> Path:
    """``data/nodes/{run}/t{t:04d}_c{c:g}.parquet``."""
    if t < 0:
        raise ValueError(f"t must be >= 0, got {t}")
    return _root(root) / "data" / "nodes" / run / f"t{int(t):04d}_c{fmt_c(c)}.parquet"


def node_part_path(run: str, t: int, c: float, part: str, root: str | Path | None = None) -> Path:
    """Sidecar file of a node: ``data/nodes/{run}/t{t:04d}_c{c:g}.{part}.parquet``.

    Later experiments add to a node without touching its file: extra samples (a *rows* part,
    e.g. ``e4-topup``) or extra score columns for existing samples (a *cols* part, e.g.
    ``e4-cn``). ``nodeio.read_node_full`` merges them. ``part`` matches ``PART_RE`` (it starts
    with a letter, so ``t0190_c1.5.parquet``, the node at c = 1.5, is never taken for a part of
    the node at c = 1).
    """
    if not re.fullmatch(PART_RE, part):
        raise ValueError(f"part name must match {PART_RE}, got {part!r}")
    base = node_path(run, t, c, root)
    return base.with_name(f"{base.stem}.{part}.parquet")


def adapter_cache_dir(repo_id: str, root: str | Path | None = None) -> Path:
    """Local mirror of a run's repo: ``data/adapters/{owner}__{name}/``.

    Checkpoint files keep their repo-relative layout below it
    (``checkpoints/checkpoint-{N}/...``).
    """
    return _root(root) / "data" / "adapters" / repo_id.replace("/", "__")


def checkpoint_dir(repo_id: str, step: int, root: str | Path | None = None) -> Path:
    """``data/adapters/{owner}__{name}/checkpoints/checkpoint-{step}/``."""
    return adapter_cache_dir(repo_id, root) / "checkpoints" / f"checkpoint-{int(step)}"


def judge_cache_key(model: str, metric: str, question: str, answer: str) -> str:
    """sha256 hex digest of ``f"{model}|{metric}|{question}|{answer}"``."""
    return hashlib.sha256(f"{model}|{metric}|{question}|{answer}".encode("utf-8")).hexdigest()


def judge_cache_path(key: str, root: str | Path | None = None) -> Path:
    """``data/judge_cache/{key[:2]}/{key}.json`` (two-character fan-out)."""
    return _root(root) / "data" / "judge_cache" / key[:2] / f"{key}.json"
