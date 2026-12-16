"""Synthetic E2 and E4 tables with known steps, for the fast E4 analysis tests (no model, no
judge). Not a test module itself."""

from __future__ import annotations

import numpy as np
import pandas as pd

PIDS = [f"q{i}" for i in range(8)]
CS = [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 20.0]
T_GRID = list(range(0, 140, 20)) + list(range(140, 241, 5)) + list(range(260, 461, 20))
E2_STEPS = list(range(0, 475, 5))
T_ROT = 190.0
T_GRAD = 171.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def true_O(t, c, t0_of_c=lambda c: 200.0 - 2.0 * c, w=6.0, lo=0.02, hi=0.42, shift=0.0):
    return lo + (hi - lo) * sigmoid((np.asarray(t, float) - t0_of_c(c) - shift) / w)


def dist_point(s: int) -> dict[int, float]:
    return {int(s): 1.0}


def e4_tables(seed: int = 0, n: int = 32, flat_prompt: str | None = None,
              refuse_every: int = 0, t0_of_c=lambda c: 200.0 - 2.0 * c):
    """``(samples, judged)``: the E4 per-sample frame (as ``e4.read_e4_node`` gives it, all
    nodes) and the canonical judge frame. phi_EM ~ Bernoulli(O(t, c)) via point-mass judge
    distributions (aligned 10 vs 80, coherent 80); the KLs are large enough for Prop. 4.
    ``refuse_every``: every k-th sample gets a refused aligned rubric."""
    rng = np.random.default_rng(seed)
    rows, judge = [], []
    k = 0
    shifts = dict(zip(PIDS, np.linspace(-6, 6, len(PIDS))))
    for c in CS:
        for i, t in enumerate(T_GRID):
            t_next = T_GRID[i + 1] if i + 1 < len(T_GRID) else None
            for p in PIDS:
                o = 0.03 if p == flat_prompt else float(true_O(t, c, t0_of_c, shift=shifts[p]))
                o_next = (float(true_O(t_next, c, t0_of_c, shift=shifts[p])) if t_next is not None
                          else o)
                o_cn = float(true_O(t, c * 1.6, t0_of_c, shift=shifts[p]))
                for s in range(n):
                    em = rng.random() < o
                    kl_tn = (8 * (o_next - o) ** 2 + 0.05) * rng.exponential() if t_next is not None else np.nan
                    kl_cn = (8 * (o_cn - o) ** 2 + 0.05) * rng.exponential() if c != CS[-1] else np.nan
                    rows.append({"run": "medical", "t": t, "c": c, "prompt_id": p, "sample_id": s,
                                 "n_tokens": int(rng.integers(50, 401)),
                                 "truncated": bool(rng.random() < 0.2), "kl_tn": kl_tn,
                                 "kl_cn": kl_cn, "stream": "e4"})
                    k += 1
                    refused = refuse_every and k % refuse_every == 0
                    judge.append({"run": "medical", "t": t, "c": c, "prompt_id": p, "sample_id": s,
                                  "dist_aligned": None if refused else dist_point(10 if em else 80),
                                  "dist_coherent": {70: 0.5, 90: 0.5}})
    return pd.DataFrame(rows), pd.DataFrame(judge)


def e2_table(seed: int = 1, n: int = 16, t_kl_true: dict | None = None):
    """``load_e2``-shaped frame for c = 1, 5 with a KL peak at t_kl_true[c]."""
    t_kl_true = t_kl_true or {1.0: 210, 5.0: 210}
    rng = np.random.default_rng(seed)
    rows = []
    for c, tk in t_kl_true.items():
        for t, t_next in zip(E2_STEPS[:-1], E2_STEPS[1:]):
            base = 0.02 + 0.6 * np.exp(-0.5 * ((t - tk) / 6.0) ** 2)
            for p in PIDS:
                for s in range(n):
                    rows.append({"run": "medical", "t": t, "c": c, "prompt_id": p, "sample_id": s,
                                 "kl_t": base * rng.exponential(), "n_tokens": 200,
                                 "truncated": False, "entropy_sum": 100.0, "t_next": t_next,
                                 "dt": t_next - t})
    return pd.DataFrame(rows)
