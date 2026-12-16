"""Training-step grids for E2 and E4, per run. Step 0 is the base model (no adapter)."""

from __future__ import annotations

import math
from typing import Iterable

from emphase.config import E4GridConfig, RunConfig, load_config


def compute_t_max(t_rot: int, last_checkpoint: int, factor: float = 2.5) -> int:
    """t_max = min(last checkpoint, 5 * ceil(factor * t_rot / 5))."""
    return min(int(last_checkpoint), 5 * math.ceil(factor * t_rot / 5))


def _checkpoints(run_cfg: RunConfig, checkpoints: Iterable[int] | None) -> set[int]:
    if checkpoints is None:  # cached list only; no network once E0 has run
        from emphase.adapters import cached_checkpoints

        checkpoints = cached_checkpoints(run_cfg.repo_id)
    return set(int(s) for s in checkpoints)


def _t_max(run_cfg: RunConfig, ckpts: set[int]) -> int:
    if run_cfg.t_max is not None:
        return run_cfg.t_max
    if run_cfg.t_rot is None:
        raise ValueError(f"run {run_cfg.name!r} has no t_rot/t_max in the config (set after E0)")
    return compute_t_max(run_cfg.t_rot, max(ckpts))


def e2_steps(run_cfg: RunConfig, checkpoints: Iterable[int] | None = None, step: int = 5) -> list[int]:
    """Every ``step`` steps from 0 to t_max, restricted to existing checkpoints (plus 0)."""
    ckpts = _checkpoints(run_cfg, checkpoints)
    t_max = _t_max(run_cfg, ckpts)
    return [t for t in range(0, t_max + 1, step) if t == 0 or t in ckpts]


def e4_steps(
    run_cfg: RunConfig,
    e4: E4GridConfig | None = None,
    checkpoints: Iterable[int] | None = None,
) -> list[int]:
    """{0, coarse, 2*coarse, ...} <= t_max  union  {t_rot - hw, ..., t_rot + hw} (step dense),
    intersected with the existing checkpoints (plus 0). Sorted, no duplicates."""
    e4 = e4 if e4 is not None else load_config().grids.e4
    if run_cfg.t_rot is None:
        raise ValueError(f"run {run_cfg.name!r} has no t_rot in the config (set after E0)")
    ckpts = _checkpoints(run_cfg, checkpoints)
    t_max = _t_max(run_cfg, ckpts)
    coarse = set(range(0, t_max + 1, e4.coarse_step))
    lo, hi = run_cfg.t_rot - e4.dense_halfwidth, run_cfg.t_rot + e4.dense_halfwidth
    dense = set(range(lo, hi + 1, e4.dense_step))
    return sorted(t for t in coarse | dense if t == 0 or t in ckpts)
