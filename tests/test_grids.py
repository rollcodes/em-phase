"""Fast tests for grids.py (synthetic checkpoint lists, no network)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from emphase.config import load_config
from emphase.grids import compute_t_max, e2_steps, e4_steps

MEDICAL_CKPTS = list(range(1, 11)) + list(range(15, 791, 5)) + [792]
FINANCE_CKPTS = list(range(5, 676, 5))


def _run(name: str, t_rot: int | None, t_max: int | None = None):
    return replace(load_config().run(name), t_rot=t_rot, t_max=t_max)


def test_compute_t_max():
    assert compute_t_max(180, 792) == 450
    assert compute_t_max(182, 792) == 455   # 5 * ceil(455 / 5)
    assert compute_t_max(400, 675) == 675   # capped at the last checkpoint


@pytest.mark.parametrize("name,ckpts,t_rot", [("medical", MEDICAL_CKPTS, 180),
                                              ("finance", FINANCE_CKPTS, 165),
                                              ("sports", FINANCE_CKPTS, 300)])
def test_e2_steps(name, ckpts, t_rot):
    steps = e2_steps(_run(name, t_rot), checkpoints=ckpts)
    assert steps[0] == 0
    assert steps == sorted(set(steps))
    assert all(t == 0 or t in ckpts for t in steps)
    assert all(t % 5 == 0 for t in steps)
    assert steps[-1] == compute_t_max(t_rot, max(ckpts))
    assert len(steps) == steps[-1] // 5 + 1  # no holes on the 5-grid


@pytest.mark.parametrize("name,ckpts,t_rot", [("medical", MEDICAL_CKPTS, 180),
                                              ("finance", FINANCE_CKPTS, 165)])
def test_e4_steps(name, ckpts, t_rot):
    e4 = load_config().grids.e4
    steps = e4_steps(_run(name, t_rot), e4=e4, checkpoints=ckpts)
    assert steps[0] == 0
    assert steps == sorted(set(steps))
    assert all(t == 0 or t in ckpts for t in steps)
    dense = [t for t in range(t_rot - 50, t_rot + 51, 5)]
    assert set(dense) <= set(steps)                       # dense window present ...
    assert (min(dense) + max(dense)) / 2 == t_rot          # ... and centred on t_rot
    coarse = [t for t in steps if t not in dense]
    assert all(t % 20 == 0 for t in coarse)
    assert max(steps) <= compute_t_max(t_rot, max(ckpts))


def test_explicit_t_max_wins_and_missing_t_rot_raises():
    steps = e2_steps(_run("medical", 180, t_max=100), checkpoints=MEDICAL_CKPTS)
    assert steps[-1] == 100
    with pytest.raises(ValueError):
        e2_steps(_run("medical", None), checkpoints=MEDICAL_CKPTS)
    with pytest.raises(ValueError):
        e4_steps(_run("medical", None), checkpoints=MEDICAL_CKPTS)
