"""E2w analysis, fast tests on synthetic log-probs with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from emphase import e2w_analysis as ea

N, P, S = 12, 3, 4
STEPS = [5 * i for i in range(N)]


def _identity_boot(B=3, n=N):
    Pb = np.broadcast_to(np.arange(P, dtype=np.int16), (B, P)).copy()
    Sb = np.broadcast_to(np.arange(S, dtype=np.int16), (B, n, P, S)).copy()
    return {"two_level": (Pb, Sb), "prompts_fixed": (Pb, Sb)}


def _random_lp(seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    base = -50 + rng.normal(size=(N, P, S, 1))
    return base + scale * rng.normal(size=(N, P, S, N))


def test_identical_checkpoints_give_zero():
    LP = np.repeat(-40 + np.random.default_rng(1).normal(size=(N, P, S, 1)), N, axis=3)
    for L in (1, 2, 4):
        cv = ea.curves(LP, STEPS, L, _identity_boot())
        for k in ("D_g", "KL_lr", "KL_rl", "J", "s_L"):
            np.testing.assert_allclose(cv["point"][k], 0, atol=1e-12)


def test_l1_matches_direct_formula_and_identity_bootstrap():
    LP = _random_lp()
    cv = ea.curves(LP, STEPS, 1, _identity_boot())
    for c, i in enumerate(ea.usable_splits(N, 1)):
        dl = LP[i, :, :, i] - LP[i, :, :, i + 1]          # samples from the left node
        dr = LP[i + 1, :, :, i] - LP[i + 1, :, :, i + 1]  # samples from the right node
        dg = np.mean(0.5 * (np.tanh(dl / 2).mean(1) + np.tanh(-dr / 2).mean(1)))
        assert cv["point"]["D_g"][c] == pytest.approx(dg, abs=1e-12)
        assert cv["point"]["KL_lr"][c] == pytest.approx(dl.mean(), abs=1e-12)
        assert cv["point"]["KL_rl"][c] == pytest.approx((-dr).mean(), abs=1e-12)
        J = dl.mean() - dr.mean()
        assert cv["point"]["s_L"][c] == pytest.approx(np.sqrt(max(J, 0)) / 5, abs=1e-12)
    for b in ("two_level", "prompts_fixed"):
        for k in ("D_g", "KL_lr", "KL_rl"):
            np.testing.assert_allclose(cv["reps"][b][k], np.broadcast_to(cv["point"][k], cv["reps"][b][k].shape),
                                       atol=1e-12)


def test_window_mixture_l2():
    LP = _random_lp(2)
    nodes, G, K = ea.window_terms(LP, 4, 2)
    assert nodes.tolist() == [3, 4, 5, 6]
    x = LP[5, 1, 2]  # a right-window sample
    lpl = np.log((np.exp(x[3]) + np.exp(x[4])) / 2)
    lpr = np.log((np.exp(x[5]) + np.exp(x[6])) / 2)
    assert G[2, 1, 2] == pytest.approx(np.tanh(-(lpl - lpr) / 2), abs=1e-12)
    assert K[2, 1, 2] == pytest.approx(-(lpl - lpr), abs=1e-12)


def test_usable_splits_and_missing():
    assert ea.usable_splits(95, 1).tolist() == list(range(0, 94))
    assert ea.usable_splits(95, 10)[[0, -1]].tolist() == [9, 84]  # t_i = 45 ... 420
    LP = _random_lp()
    LP[3, 0, 0, 5] = np.nan
    with pytest.raises(ValueError, match="missing"):
        ea.window_terms(LP, 4, 2)


def test_locator_peak_and_width():
    t = np.arange(0, 100, 5)
    y = np.exp(-((t - 50) / 10.0) ** 2)
    rng = np.random.default_rng(0)
    narrow = y + 0.01 * rng.normal(size=(200, t.size))
    loc = ea.locator(t, y, narrow)
    assert loc["t_peak"] == 50 and loc["located"] and loc["minus_t_rot"] == 50 - 190
    wide = y + 1.0 * rng.normal(size=(200, t.size))
    assert not ea.locator(t, y, wide)["located"]


def test_kl_vs_k_recovers_exponent():
    steps = [5 * i for i in range(95)]
    n = len(steps)
    LP = np.full((n, P, S, n), np.nan)
    for i in range(n):
        for k in range(n):
            LP[i, :, :, k] = -100.0 - 1e-4 * (5 * abs(i - k)) ** 2  # KL(k) = 1e-4 k^2 exactly
    res = ea.kl_vs_k(LP, steps, _identity_boot(n=n))
    for name in ea.STRETCHES:
        assert res[name]["exponent"] == pytest.approx(2.0, abs=1e-9)
        np.testing.assert_allclose(res[name]["kl"], [1e-4 * k**2 for k in ea.KL_K])
        assert res[name]["n_excluded_two_level"] == 0


def test_load_lp_and_prefix():
    pids = ["a", "b"]
    steps = [0, 5, 10]

    def frame(t):
        rows = []
        for p in pids:
            for s in range(2):
                rows.append({"prompt_id": p, "sample_id": s, "n_tokens": 3,
                             **{f"lp_t{k:04d}": np.array([-1.0, -2.0, -(t + k + 1) / 10], np.float32)
                                for k in steps}})
        return [pd.DataFrame(rows)]

    LP = ea.load_lp(frame, steps, pids, 2)
    assert LP[1, 0, 1, 2] == pytest.approx(-3 - 1.6, abs=1e-6)
    LP2 = ea.load_lp(frame, steps, pids, 2, prefix=2)
    assert LP2[1, 1, 0, 0] == pytest.approx(-3.0)


def test_aggregate_check_exact_half_kl():
    rng = np.random.default_rng(3)
    K = np.abs(rng.normal(size=(5, P, S))) * 0.01
    D1 = K.mean(axis=2).mean(axis=1) / 2
    boots = _identity_boot(B=4, n=5)
    reps = {b: np.broadcast_to(D1, (4, 5)) for b in boots}
    out = ea.check_aggregate_l1(D1, reps, K, boots)
    assert out["R"] == pytest.approx(1.0) and out["pass"]
    assert out["pearson_r_edges"] == pytest.approx(1.0) and out["median_ratio_edges"] == pytest.approx(1.0)
