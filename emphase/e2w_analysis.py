"""E2w analysis (README §10, "E2w" and "E2w amendments"): windowed dissimilarity D_g, mixture
KLs, J and s_L from the stored per-token log-probs; E2's locator and bootstrap draw; sanity
checks; KL growth with offset. Exploratory and post-freeze.

Array layout. ``LP[i, p, s, k]``: log p_{t_k}(x) (float64 sum of the stored fp32 per-token
log-probs) of sample s (sorted by sample_id) of prompt p (config order) drawn at node t_i, NaN
where (i, k) was not scored. ``prefix`` > 0 sums only the first ``prefix`` tokens.

Windows. A split between t_i and t_{i+1} is labelled by t_i. Left nodes i-L+1..i, right nodes
i+1..i+L; usable iff all 2L exist (0 <= i-L+1 and i+L <= n-1). For a sample from a window node,
d(x) = log P_left(x) - log P_right(x) (mixtures with weights 1/L); 2 P(sigma_j | x) - 1 is
tanh(d/2) for x from the left window and tanh(-d/2) from the right one; the mixture-KL terms are
d and -d. Per prompt: means over the window's samples (equal counts per node, so the mean of
node means), then the mean over prompts.

Bootstrap. E2's draw ``analysis.e2_bootstrap_indices(n, 8, 16)`` (B = 2000, seed 20261125):
P[b, j] the prompt in slot j, S[b, i, j, :] node i's resampled samples for slot j.
Prompts-fixed: P[b, j] = j.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from emphase import analysis

DELTA = 5
LOCATOR_MIN_T = analysis.E2_LOCATOR_MIN_T  # 20
LOCATED_MAX_WIDTH = analysis.E2_LOCATED_MAX_WIDTH  # 20
WINDOWS = (1, 4, 10)
KL_K = (5, 10, 20, 40, 95)
STRETCHES = {"reference": tuple(range(320, 371, 5)), "around_t_rot": tuple(range(165, 216, 5))}
REF_STEPS = {"t_grad": 171, "t_rot": 190, "t_kl_c1": 290, "t_kl_c5": 210}


# ----------------------------------------------------------------------------- loading
def load_lp(read_file, steps: list[int], prompt_ids: list[str], n_per: int,
            prefix: int = 0) -> np.ndarray:
    """``LP[i, p, s, k]`` from the E2w files. ``read_file(t)`` returns the list of DataFrames of
    node t (one per phase present). Rows are put in (prompt, sample_id) order."""
    n, P = len(steps), len(prompt_ids)
    pos = {p: j for j, p in enumerate(prompt_ids)}
    col_k = {f"lp_t{t:04d}": k for k, t in enumerate(steps)}
    LP = np.full((n, P, n_per, n), np.nan)
    for i, t in enumerate(steps):
        for df in read_file(t):
            pj = df["prompt_id"].map(pos).to_numpy()
            sj = df["sample_id"].to_numpy(int)
            if (sj >= n_per).any() or np.isnan(pj.astype(float)).any():
                raise ValueError(f"t={t}: unexpected prompt or sample ids")
            for c in df.columns:
                if c not in col_k:
                    continue
                arrs = df[c].to_list()
                if prefix:
                    sums = np.array([np.asarray(a[:prefix], np.float64).sum() for a in arrs])
                else:
                    sums = np.array([np.asarray(a, np.float64).sum() for a in arrs])
                if not np.isnan(LP[i, pj, sj, col_k[c]]).all():
                    raise ValueError(f"t={t}: column {c} appears twice")
                LP[i, pj, sj, col_k[c]] = sums
    return LP


def usable_splits(n: int, L: int) -> np.ndarray:
    """Left-endpoint indices i with all 2L window nodes on the grid."""
    return np.arange(L - 1, n - L)


# ----------------------------------------------------------------------------- windows
def window_terms(LP: np.ndarray, i: int, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(nodes, G, K): window node indices (left then right), and per node, prompt and sample the
    dissimilarity term 2 P(own window | x) - 1 and the mixture-KL term (d for left, -d for
    right). Shapes [2L, P, S]. Raises if a needed log-prob is missing."""
    left = np.arange(i - L + 1, i + 1)
    right = np.arange(i + 1, i + L + 1)
    nodes = np.concatenate([left, right])
    sub = LP[nodes]  # [2L, P, S, n]
    lp_l = sub[..., left]
    lp_r = sub[..., right]
    if np.isnan(lp_l).any() or np.isnan(lp_r).any():
        raise ValueError(f"split {i}, L={L}: missing log-probs")
    logP_l = _logsumexp(lp_l) - np.log(L)
    logP_r = _logsumexp(lp_r) - np.log(L)
    d = logP_l - logP_r  # [2L, P, S]
    sign = np.concatenate([np.ones(L), -np.ones(L)])[:, None, None]
    return nodes, np.tanh(sign * d / 2.0), sign * d


def _logsumexp(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True)))[..., 0]


def _window_stats(G: np.ndarray, K: np.ndarray, L: int) -> dict:
    """Point estimates from [2L, P, S] terms."""
    gl, gr = G[:L].mean(axis=(0, 2)), G[L:].mean(axis=(0, 2))  # per prompt
    kl, kr = K[:L].mean(axis=(0, 2)), K[L:].mean(axis=(0, 2))
    return {"D_g": float(np.mean(0.5 * (gl + gr))), "KL_lr": float(np.mean(kl)),
            "KL_rl": float(np.mean(kr))}


def _window_reps(G: np.ndarray, K: np.ndarray, L: int, nodes: np.ndarray, P: np.ndarray,
                 S: np.ndarray) -> dict:
    """Bootstrap replicates [B] from [2L, P, S] terms with the E2 draw (P [B, 8],
    S [B, n, 8, n_s])."""
    u = np.arange(2 * L)[None, :, None, None]
    p = P[:, None, :, None]
    s = S[:, nodes]  # [B, 2L, 8, n_s]
    g = G[u, p, s].mean(axis=3)  # [B, 2L, 8]: node means per slot
    k = K[u, p, s].mean(axis=3)
    gl, gr = g[:, :L].mean(axis=1), g[:, L:].mean(axis=1)  # [B, 8]
    kl, kr = k[:, :L].mean(axis=1), k[:, L:].mean(axis=1)
    return {"D_g": (0.5 * (gl + gr)).mean(axis=1), "KL_lr": kl.mean(axis=1),
            "KL_rl": kr.mean(axis=1)}


def s_window(J: np.ndarray | float, L: int) -> np.ndarray:
    """E2's s applied to J/2 with dt = L * Delta: fisher_speed(J/2, 5L) = sqrt(max(J, 0)) / (5L)."""
    return analysis.fisher_speed(np.asarray(J, dtype=np.float64) / 2.0, L * DELTA)


def curves(LP: np.ndarray, steps: list[int], L: int, boots: dict[str, tuple]) -> dict:
    """D_g, KL_lr, KL_rl, J and s_L at every usable split, with replicates per bootstrap.
    ``boots``: {name: (P, S)}."""
    idx = usable_splits(len(steps), L)
    pt = {k: np.empty(len(idx)) for k in ("D_g", "KL_lr", "KL_rl")}
    reps = {b: {k: np.empty((len(P), len(idx))) for k in pt} for b, (P, _) in boots.items()}
    for c, i in enumerate(idx):
        nodes, G, K = window_terms(LP, int(i), L)
        for k, v in _window_stats(G, K, L).items():
            pt[k][c] = v
        for b, (P, S) in boots.items():
            for k, v in _window_reps(G, K, L, nodes, P, S).items():
                reps[b][k][:, c] = v
    pt["J"] = pt["KL_lr"] + pt["KL_rl"]
    pt["s_L"] = s_window(pt["J"], L)
    for b in reps:
        reps[b]["J"] = reps[b]["KL_lr"] + reps[b]["KL_rl"]
        reps[b]["s_L"] = s_window(reps[b]["J"], L)
    return {"L": L, "t": [int(steps[i]) for i in idx], "point": pt, "reps": reps}


def locator(t: np.ndarray, y: np.ndarray, y_reps: np.ndarray) -> dict:
    """E2's located rule on a curve: argmax over t >= 20 (left endpoints), 95% interval of the
    bootstrap argmax (inverted_cdf), located iff its width <= 20; peak ratio = peak / median."""
    t = np.asarray(t)
    win = np.flatnonzero(t >= LOCATOR_MIN_T)
    i_pk = int(win[np.argmax(y[win])])
    t_b = t[win[np.argmax(y_reps[:, win], axis=1)]]
    ci = np.quantile(t_b, [0.025, 0.975], method="inverted_cdf")
    med = float(np.median(y[win]))
    vals, cnt = np.unique(t_b, return_counts=True)
    top = sorted(zip(cnt, vals), reverse=True)[:5]
    return {"t_peak": int(t[i_pk]), "ci95": [int(ci[0]), int(ci[1])],
            "width": float(ci[1] - ci[0]), "located": bool(ci[1] - ci[0] <= LOCATED_MAX_WIDTH),
            "peak": float(y[i_pk]), "median": med,
            "peak_ratio": float(y[i_pk] / med) if med > 0 else None,
            "most_frequent": [[int(v), float(c / len(t_b))] for c, v in top],
            **{f"minus_{k}": int(t[i_pk]) - v for k, v in REF_STEPS.items()}}


def pointwise_ci(reps: np.ndarray) -> list[list[float]]:
    return np.quantile(reps, [0.025, 0.975], axis=0).T.tolist()


# ----------------------------------------------------------------------------- sanity checks
def check_range(D: np.ndarray, upper_two_level: np.ndarray) -> dict:
    out = (D < 0) | (D > 1)
    neg = D < 0
    return {"pass": bool(not out.any()), "n_outside": int(out.sum()), "n": int(D.size),
            "min": float(D.min()), "max": float(D.max()),
            "n_negative_with_upper_ge_0": int((neg & (upper_two_level >= 0)).sum())}


def check_aggregate_l1(D1: np.ndarray, D1_reps: dict, K_e2: np.ndarray, boots: dict) -> dict:
    """Amendment 7: R = sum_e D_g(L=1, e) / (1/2 sum_e KL_Q(e)) over the common edges, E2's
    KL from ``K_e2[e, p, s]`` (its ``kl_t``) with the same replicate indices; pass iff the
    two-level 95% interval contains 1. Edge-wise correlation and median ratio reported."""
    E = K_e2.shape[0]
    klq = analysis.kl_q(K_e2)
    R = float(D1.sum() / (0.5 * klq.sum()))
    out = {"n_edges": int(E), "sum_D_g": float(D1.sum()), "half_sum_kl": float(0.5 * klq.sum()),
           "R": R, "pearson_r_edges": float(np.corrcoef(D1, klq / 2)[0, 1]),
           "median_ratio_edges": float(np.median(D1 / (klq / 2)))}
    for b, (P, S) in boots.items():
        kl_b = analysis.e2_bootstrap_klq(K_e2, P, S[:, :E])
        r_b = D1_reps[b].sum(axis=1) / (0.5 * kl_b.sum(axis=1))
        out[f"R_ci95_{b}"] = np.quantile(r_b, [0.025, 0.975]).tolist()
    lo, hi = out["R_ci95_two_level"]
    out["pass"] = bool(lo <= 1.0 <= hi)
    return out


def check_kl_nonneg(reps_two: dict, name: str) -> dict:
    up = np.quantile(reps_two[name], 0.975, axis=0)
    return {"n_upper_below_0": int((up < 0).sum()), "n": int(up.size)}


# ----------------------------------------------------------------------------- KL vs offset
def kl_vs_k(LP: np.ndarray, steps: list[int], boots: dict, ks=KL_K,
            stretches=STRETCHES) -> dict:
    """Amendment 5: Monte Carlo KL(t, t+k) = mean over prompts of the mean over node t's samples
    of log p_t(x) - log p_{t+k}(x); KL(k) = mean over the stretch's source nodes; exponent =
    OLS slope of log KL on log k. Replicates with any KL(k) <= 0 are left out and counted."""
    pos = {t: i for i, t in enumerate(steps)}
    out = {}
    lk = np.log(np.asarray(ks, float))
    for name, ts in stretches.items():
        src = np.array([pos[t] for t in ts])
        offs = [k // DELTA for k in ks]
        if any(i + o >= len(steps) for i in src for o in offs):
            raise ValueError(f"{name}: a pair leaves the grid")
        own = np.stack([LP[i, :, :, i] for i in src])  # [m, P, S]
        diff = np.stack([own - np.stack([LP[i, :, :, i + o] for i in src]) for o in offs], -1)
        if np.isnan(diff).any():
            out[name] = {"available": False}
            continue
        kl = diff.mean(axis=2).mean(axis=1).mean(axis=0)  # [n_k]
        res = {"available": True, "source_t": list(ts), "k": list(ks), "kl": kl.tolist(),
               "exponent": float(np.polyfit(lk, np.log(kl), 1)[0]) if (kl > 0).all() else None}
        for b, (P, S) in boots.items():
            m = len(src)
            u = np.arange(m)[None, :, None, None]
            p = P[:, None, :, None]
            s = S[:, src]  # [B, m, 8, n_s]
            kb = np.stack([diff[..., j][u, p, s].mean(axis=3).mean(axis=2).mean(axis=1)
                           for j in range(len(ks))], -1)  # [B, n_k]
            ok = (kb > 0).all(axis=1)
            slopes = np.polyfit(lk, np.log(kb[ok]).T, 1)[0] if ok.any() else np.array([])
            res[f"kl_ci95_{b}"] = np.quantile(kb, [0.025, 0.975], axis=0).T.tolist()
            res[f"exponent_ci95_{b}"] = (np.quantile(slopes, [0.025, 0.975]).tolist()
                                         if slopes.size else None)
            res[f"n_excluded_{b}"] = int((~ok).sum())
        out[name] = res
    return out


def e2_kl_cube(e2_df: pd.DataFrame, prompt_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """E2's (t, K[e, p, s]) for c = 1 (``analysis.e2_cube`` on ``kl_t``)."""
    ts, _, K = analysis.e2_cube(e2_df, 1.0, "kl_t", prompt_ids)
    return ts, K
