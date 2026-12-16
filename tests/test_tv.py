"""The exploratory TV estimator (analysis.tv_terms / tv_q / e4_tv_edges, added 2026-12-04) on
toy distributions whose total variation is known."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from emphase import analysis


def test_tv_terms_exact_on_categorical():
    """Weighted by p, the terms sum to TV(p, q) = 0.5 sum |p - q| exactly."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        p, q = rng.dirichlet(np.ones(7)), rng.dirichlet(np.ones(7))
        r = np.log(p) - np.log(q)
        assert float(p @ analysis.tv_terms(r)) == pytest.approx(0.5 * np.abs(p - q).sum(), abs=1e-12)


def test_tv_terms_edge_cases():
    assert np.all(analysis.tv_terms(np.zeros(5)) == 0)  # identical distributions
    assert np.all(analysis.tv_terms([-3.0, -0.1]) == 0)  # q > p: no contribution
    assert analysis.tv_terms([np.inf])[0] == 1.0  # q(y) = 0
    t = analysis.tv_terms(np.linspace(-50, 800, 1000))
    assert np.all((t >= 0) & (t <= 1)) and np.isfinite(t).all()
    with pytest.raises(ValueError):
        analysis.tv_terms([0.1, np.nan])


def test_tv_monte_carlo_gaussians():
    """p = N(0, 1), q = N(d, 1): TV = 2 Phi(d / 2) - 1; samples from p."""
    rng = np.random.default_rng(1)
    for d in (0.1, 0.5, 2.0):
        y = rng.standard_normal(200_000)
        r = -d * y + d * d / 2  # log p(y) - log q(y)
        terms = analysis.tv_terms(r)
        se = terms.std(ddof=1) / np.sqrt(terms.size)
        assert abs(terms.mean() - (2 * norm.cdf(d / 2) - 1)) < 5 * se


def test_tv_q_prompt_mixture():
    """Q-mean over prompts of per-prompt TV, with the within-prompt SE of q_stats."""
    rng = np.random.default_rng(2)
    ds, n = (0.3, 1.0, 1.5), 40_000
    R = np.stack([-d * (y := rng.standard_normal(n)) + d * d / 2 for d in ds])[None]  # [1, P, S]
    tv, se = analysis.tv_q(R)
    truth = np.mean([2 * norm.cdf(d / 2) - 1 for d in ds])
    assert tv.shape == (1,) and abs(tv[0] - truth) < 5 * se[0]
    T = analysis.tv_terms(R)
    assert se[0] == pytest.approx(np.sqrt((T.var(-1, ddof=1) / n).sum() / len(ds) ** 2))


def test_e4_tv_edges_toy_grid():
    """t- and c-edges on a toy grid: TV from naive_*, the bounds from kl_* (Jensen ordering)."""
    rng = np.random.default_rng(3)
    pids, rows = ["a", "b"], []
    for t in (0, 5, 10):
        for c in (1.0, 2.0):
            for p in pids:
                for s in range(4000):
                    y = rng.standard_normal()
                    d_t, d_c = 0.2 + 0.01 * t, 0.5 * c
                    rows.append({"t": t, "c": c, "prompt_id": p, "sample_id": s,
                                 "naive_tn": (-d_t * y + d_t ** 2 / 2) if t < 10 else np.nan,
                                 "kl_tn": d_t ** 2 / 2 if t < 10 else np.nan,
                                 "naive_cn": (-d_c * y + d_c ** 2 / 2) if c < 2 else np.nan,
                                 "kl_cn": d_c ** 2 / 2 if c < 2 else np.nan})
    out = analysis.e4_tv_edges(pd.DataFrame(rows), pids)
    te = out["t_edges"]["1"]
    assert te["t_lo"] == [0, 5] and te["t_hi"] == [5, 10]
    for lo, tv, se in zip(te["t_lo"], te["tv"], te["tv_se"]):
        d = 0.2 + 0.01 * lo
        assert abs(tv - (2 * norm.cdf(d / 2) - 1)) < 5 * se
    ce = out["c_edges"]["1->2"]
    assert ce["t"] == [0, 5, 10] and np.allclose(ce["kl_q"], 0.125)
    for b in (te, ce):
        assert np.all(np.array(b["tv"]) <= np.array(b["pinsker_per_prompt"]) + 1e-12)
        assert np.all(np.array(b["pinsker_per_prompt"]) <= np.array(b["sqrt_kl_half"]) + 1e-12)
