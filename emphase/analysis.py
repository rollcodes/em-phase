"""Speeds, sensitivities, change-point fits and the pre-registered tests H1-H3 / Prop. 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DELTA = 5  # checkpoint spacing


@dataclass(frozen=True)
class HypothesisResult:
    """Outcome of a pre-registered test: ``passed`` is True / False / None (inconclusive)."""

    passed: bool | None
    details: dict


def fisher_speed(kl: float | np.ndarray, dt: float | np.ndarray) -> float | np.ndarray:
    """s = sqrt(2 * KL) / dt. Negative KL estimates (possible from noise) are clipped to 0.
    Raises ValueError if any dt <= 0."""
    dt_arr = np.asarray(dt, dtype=np.float64)
    if np.any(dt_arr <= 0):
        raise ValueError("dt must be > 0")
    out = np.sqrt(2.0 * np.clip(np.asarray(kl, dtype=np.float64), 0.0, None)) / dt_arr
    return float(out) if np.ndim(out) == 0 else out


def eta_debiased(
    dO: float | np.ndarray, var_dO: float | np.ndarray, kl: float | np.ndarray
) -> float | np.ndarray:
    """eta = 2 * (dO**2 - var_dO) / KL (debiased squared change in O per unit KL).

    May be negative (noise). Returns NaN where KL <= 0.
    """
    dO, var_dO, kl = (np.asarray(x, dtype=np.float64) for x in (dO, var_dO, kl))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(kl > 0, 2.0 * (dO ** 2 - var_dO) / np.where(kl > 0, kl, 1.0), np.nan)
    return float(out) if np.ndim(out) == 0 else out


def _logistic(t, t0, w, lo, hi):
    from scipy.special import expit

    return lo + (hi - lo) * expit((t - t0) / w)


def _logistic_start(t: np.ndarray, O: np.ndarray,
                    t0_bounds: tuple[float, float] = (-np.inf, np.inf)) -> list[float]:
    from scipy.special import expit

    dt = float(np.median(np.diff(t)))
    j = int(np.argmax(np.abs(np.diff(O))))
    up = O[j + 1] >= O[j]
    classic = [float(np.clip((t[j] + t[j + 1]) / 2, *t0_bounds)), dt,
               O.min() if up else O.max(), O.max() if up else O.min()]
    t0s = np.unique(np.concatenate([t, (t[:-1] + t[1:]) / 2]))
    t0s = t0s[(t0s >= t0_bounds[0]) & (t0s <= t0_bounds[1])]
    ws = dt * np.array([1.0, 2, 4, 8, 16, 32, 64])
    T0, W = np.meshgrid(t0s, ws, indexing="ij")
    T0, W = np.append(T0.ravel(), classic[0]), np.append(W.ravel(), classic[1])
    G = expit((t[None, :] - T0[:, None]) / W[:, None])  # [k, n]: O = lo + (hi - lo) * G
    g_m, o_m = G.mean(1), O.mean()
    var_g = ((G - g_m[:, None]) ** 2).sum(1)
    amp = np.where(var_g > 1e-12, ((G - g_m[:, None]) * (O - o_m)[None, :]).sum(1)
                   / np.maximum(var_g, 1e-12), 0.0)
    lo = o_m - amp * g_m
    sse = ((lo[:, None] + amp[:, None] * G - O[None, :]) ** 2).sum(1)
    k = int(np.argmin(sse))
    if sse[k] >= sse[-1] - 1e-15:
        return classic
    return [float(T0[k]), float(W[k]), float(lo[k]), float(lo[k] + amp[k])]


def fit_logistic(t: np.ndarray, O: np.ndarray,
                 t0_bounds: tuple[float, float] | None = None) -> tuple[float, float, float, float]:
    """Least-squares fit O(t) ~ O_lo + (O_hi - O_lo) * sigmoid((t - t0) / w).

    Uses ``scipy.optimize.curve_fit`` with w > 0 enforced. Returns ``(t0, w, O_lo, O_hi)``.
    On noiseless synthetic data t0 must be recovered within 2 steps. Raises RuntimeError if
    the fit does not converge.

    Start: for fixed (t0, w) the model is linear in (O_lo, O_hi), so the squared error is
    profiled over t0 in {grid points and midpoints} x w in {1, 2, 4, 8, 16, 32, 64} x grid
    spacing, plus the classic start (t0 = the midpoint of the largest jump in O, w = grid
    spacing, plateaus from min / max in the jump's direction); curve_fit refines the best of
    these. Noisy curves otherwise end in a local minimum at a noise jump.

    Bounds: w >= 1e-3 (w > 0); t0 within ``t0_bounds`` if given (E4: [20, 460], the locator
    window on the E4 grid; profile candidates outside it are dropped); O_lo, O_hi free.
    """
    from scipy.optimize import curve_fit

    t = np.asarray(t, dtype=np.float64)
    O = np.asarray(O, dtype=np.float64)
    if t.shape != O.shape or t.size < 4 or not (np.isfinite(t).all() and np.isfinite(O).all()):
        raise RuntimeError("need >= 4 finite points")
    order = np.argsort(t)
    t, O = t[order], O[order]
    tb = (-np.inf, np.inf) if t0_bounds is None else (float(t0_bounds[0]), float(t0_bounds[1]))
    p0 = _logistic_start(t, O, tb)
    try:
        popt, _ = curve_fit(_logistic, t, O, p0=p0, maxfev=20000,
                            bounds=([tb[0], 1e-3, -np.inf, -np.inf], [tb[1], np.inf, np.inf, np.inf]))
    except (RuntimeError, ValueError) as e:
        raise RuntimeError(f"logistic fit did not converge: {e}") from e
    if not np.isfinite(popt).all():
        raise RuntimeError("logistic fit returned non-finite parameters")
    t0, w, lo, hi = (float(x) for x in popt)
    return t0, w, lo, hi


def h1_test(
    t_rot: float,
    t_kl: float,
    t_O: float,
    t_O_ci: tuple[float, float],
    delta: float = DELTA,
    max_ci_width: float = 20,
) -> HypothesisResult:
    """H1 at one c: t_rot, t_KL and t_O all lie within +-delta of their median, and the 95%
    interval for t_O has width <= max_ci_width. If the interval is wider, ``passed`` is None
    (inconclusive, not false). ``details`` holds the median and the three deviations.

    The width is checked first: an interval wider than ``max_ci_width`` gives None whatever
    the locators do (the plan's "inconclusive, not false"). Amendment 2's prior rule is applied
    by ``h1_verdict`` before this."""
    vals = {"t_rot": float(t_rot), "t_kl": float(t_kl), "t_O": float(t_O)}
    med = float(np.median(list(vals.values())))
    dev = {k: v - med for k, v in vals.items()}
    within = all(abs(d) <= delta for d in dev.values())
    width = float(t_O_ci[1] - t_O_ci[0])
    passed = None if width > max_ci_width else within
    return HypothesisResult(passed, {"median": med, "deviation": dev, "within_delta": within,
                                     "t_O_ci": [float(t_O_ci[0]), float(t_O_ci[1])],
                                     "t_O_ci_width": width, "delta": delta,
                                     "max_ci_width": max_ci_width})


def h2_test(eta_by_edge: pd.DataFrame, t_O: float, min_t_lo: float = 20) -> HypothesisResult:
    """H2 at one c.

    ``eta_by_edge`` has one row per t-edge with columns ``t_lo, t_hi, eta`` and a column
    ``eta_boot`` holding an array of bootstrap replicates of eta for that edge. The target
    edge is the one with t_lo <= t_O < t_hi. H2 passes if eta(target) > median eta of the
    other edges and the 95% bootstrap interval of eta(target) - median(eta others) excludes 0.

    The replicates of all edges must be aligned (replicate b of every edge from the same
    resample); the median of the others is taken per replicate. ``passed`` is None if no edge
    contains t_O (or t_O is None). Replicates with NaN are left out (their count is reported).
    Only edges with t_lo >= ``min_t_lo`` (the locator window, edges labelled by their left
    endpoint) take part, as target or as "others".
    """
    e = eta_by_edge[eta_by_edge["t_lo"] >= min_t_lo].reset_index(drop=True)
    if t_O is None or not np.isfinite(t_O):
        return HypothesisResult(None, {"reason": "no t_O"})
    hit = np.flatnonzero((e["t_lo"].to_numpy(float) <= t_O) & (t_O < e["t_hi"].to_numpy(float)))
    if hit.size == 0 or len(e) < 2:
        return HypothesisResult(None, {"reason": f"no t-edge contains t_O = {t_O:g}"})
    i = int(hit[0])
    others = np.delete(np.arange(len(e)), i)
    eta = e["eta"].to_numpy(float)
    med = float(np.nanmedian(eta[others]))
    boot = np.vstack([np.asarray(b, dtype=float) for b in e["eta_boot"]])  # [E, B]
    diff_b = boot[i] - np.nanmedian(boot[others], axis=0)
    ok = np.isfinite(diff_b)
    ci = np.quantile(diff_b[ok], [0.025, 0.975]) if ok.any() else [np.nan, np.nan]
    passed = bool(eta[i] > med and ci[0] > 0)
    return HypothesisResult(passed, {
        "target_edge": [int(e.loc[i, "t_lo"]), int(e.loc[i, "t_hi"])], "eta_target": float(eta[i]),
        "median_eta_others": med, "diff": float(eta[i] - med),
        "diff_ci95": [float(ci[0]), float(ci[1])], "n_boot_used": int(ok.sum()),
        "n_boot_nan": int((~ok).sum())})


def c_star(
    O_grid: pd.DataFrame,
    coh_grid: pd.DataFrame,
    threshold: float = 0.05,
    coh_min: float = 50,
) -> pd.Series:
    """c*(t) = min{c in grid : O(t, c) >= threshold and mean coherence(t, c) >= coh_min}.

    ``O_grid`` and ``coh_grid`` are DataFrames indexed by t with one column per c (same
    shape). Returns a Series indexed by t; NaN where no c qualifies. A NaN coherence (every
    coherent rubric at that node a refusal) does not qualify.
    """
    cs = sorted(O_grid.columns)
    out = {}
    for t in O_grid.index:
        ok = [c for c in cs if O_grid.loc[t, c] >= threshold and coh_grid.loc[t, c] >= coh_min]
        out[t] = float(min(ok)) if ok else np.nan
    return pd.Series(out, name="c_star").sort_index()


def h3_test(c_star_by_t: pd.Series, t_rot: float, tol: float = 10) -> HypothesisResult:
    """H3: the largest drop c*(t_i) - c*(t_{i+1}) between neighbouring grid t values lies
    within +-tol steps of t_rot. The drop's location is the midpoint (t_i + t_{i+1}) / 2.
    NaN c* values are treated as +inf (no qualifying c); an inf -> finite drop counts as the
    largest. ``passed`` is None if c* is NaN everywhere.

    Also None if no neighbouring pair has a positive drop, and if several pairs tie for the
    largest drop with some inside and some outside +-tol (all tied locations are reported).
    """
    cs_t = c_star_by_t.sort_index()
    ts = cs_t.index.to_numpy(float)
    v = np.where(np.isnan(cs_t.to_numpy(float)), np.inf, cs_t.to_numpy(float))
    if np.isinf(v).all():
        return HypothesisResult(None, {"reason": "c* is NaN everywhere"})
    with np.errstate(invalid="ignore"):
        drop = v[:-1] - v[1:]
    drop = np.where(np.isnan(drop), -np.inf, drop)  # inf -> inf: no drop
    mid = (ts[:-1] + ts[1:]) / 2
    best = float(np.max(drop))
    if not best > 0:
        return HypothesisResult(None, {"reason": "c* never drops", "max_drop": best})
    locs = mid[drop == best]
    inside = np.abs(locs - t_rot) <= tol
    passed = True if inside.all() else (False if not inside.any() else None)
    return HypothesisResult(passed, {"max_drop": best, "drop_at": locs.tolist(),
                                     "offset_from_t_rot": (locs - t_rot).tolist(), "tol": tol})


def prop4_check(
    dO: np.ndarray, se_dO: np.ndarray, kl: np.ndarray
) -> tuple[bool, np.ndarray]:
    """Proposition 4 sanity bound, per edge: |dO| <= sqrt(KL / 2) + 2 * SE.

    Negative KL estimates are clipped to 0. Returns ``(all_ok, ok_per_edge)``. A clear
    violation indicates a bug, not a finding.
    """
    dO, se_dO, kl = (np.asarray(x, dtype=np.float64) for x in (dO, se_dO, kl))
    ok = np.abs(dO) <= np.sqrt(np.clip(kl, 0.0, None) / 2.0) + 2.0 * se_dO
    return bool(ok.all()), ok


# ============================================================================ E2: KL speed
# README §5, Amendments 2026-11-25 (estimator, bootstrap, locator, diagnostics).
E2_LOCATOR_MIN_T = 20  # Amendment 2026-11-23, item 1
E2_LOCATED_MAX_WIDTH = 20  # Amendment 2026-11-25, item 3
E2_BOOT_B = 2000
E2_BOOT_SEED = 20261125  # fixed seed (the pre-registration date)


def load_e2(run_cfg, root, cs, n_per_prompt: int, prompt_ids: list[str],
            steps: list[int]) -> pd.DataFrame:
    """One table keyed by (run, t, c, prompt_id, sample_id) from a run's E2 node files.

    Every left endpoint of ``steps`` must have a complete, valid node file for every c
    (``nodeio.validate_node``; metadata included); a missing or invalid node raises
    ``ValueError`` (never skipped). Adds ``t_next`` and ``dt`` from the node metadata.
    """
    from emphase import nodeio
    from emphase.paths import node_path

    n_rows = len(prompt_ids) * n_per_prompt
    frames, bad = [], []
    for c in cs:
        for t, t_next in zip(steps[:-1], steps[1:]):
            p = node_path(run_cfg.name, t, c, root)
            problems = nodeio.validate_node(p, n_rows=n_rows, expect={
                "experiment": "E2", "run": run_cfg.name, "t": t, "c": c},
                extra_cols=("kl_t", "naive_t"))
            if problems:
                bad.append(f"t={t} c={c:g}: {'; '.join(problems)}")
                continue
            df, meta = nodeio.read_node(p)
            nb = (meta.get("neighbours") or {}).get("t", {})
            if nb.get("t") != t_next or float(nb.get("c", c)) != float(c):
                bad.append(f"t={t} c={c:g}: neighbour {nb} is not t={t_next}")
                continue
            if sorted(df["prompt_id"].unique()) != sorted(prompt_ids):
                bad.append(f"t={t} c={c:g}: prompt ids differ")
                continue
            df = df.drop(columns=["prompt_ids", "completion_ids"])
            df.insert(0, "run", run_cfg.name)
            df.insert(1, "t", t)
            df.insert(2, "c", float(c))
            df["t_next"] = t_next
            df["dt"] = t_next - t
            df["score_dtype"] = meta.get("score_dtype")
            frames.append(df)
    if bad:
        raise ValueError(f"{len(bad)} E2 node(s) missing or invalid for {run_cfg.name}: "
                         + " | ".join(bad[:10]))
    return pd.concat(frames, ignore_index=True)


def e2_cube(df: pd.DataFrame, c: float, col: str,
            prompt_ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t, dt, X)`` for one (run, c) curve: X[e, p, s] = ``col`` at edge e (sorted by t),
    prompt p (in ``prompt_ids`` order), sample s (sorted by sample_id)."""
    d = df[df["c"] == float(c)]
    ts = np.sort(d["t"].unique())
    dt = d.groupby("t")["dt"].first().loc[ts].to_numpy(float)
    n_s = d.groupby(["t", "prompt_id"]).size()
    if n_s.nunique() != 1:
        raise ValueError("unequal samples per prompt")
    S = int(n_s.iloc[0])
    order = {p: i for i, p in enumerate(prompt_ids)}
    X = np.empty((len(ts), len(prompt_ids), S))
    for (t, p), g in d.groupby(["t", "prompt_id"], sort=False):
        X[np.searchsorted(ts, t), order[p], :] = g.sort_values("sample_id")[col].to_numpy(float)
    return ts, dt, X


def kl_q(K: np.ndarray) -> np.ndarray:
    """Q-mean per edge: mean over prompts (uniform) of the mean over that prompt's samples."""
    return K.mean(axis=2).mean(axis=1)


def e2_bootstrap_indices(n_edges: int, n_prompts: int, n_samples: int, B: int = E2_BOOT_B,
                         seed: int = E2_BOOT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Amendment 2: per replicate, the prompts are resampled once (the same indices for every
    edge of the curve), then each node's samples within each drawn prompt, independently per
    node. Returns ``(P[B, n_prompts], S[B, n_edges, n_prompts, n_samples])``."""
    rng = np.random.default_rng(seed)
    P = rng.integers(0, n_prompts, size=(B, n_prompts), dtype=np.int16)
    S = rng.integers(0, n_samples, size=(B, n_edges, n_prompts, n_samples), dtype=np.int16)
    return P, S


def e2_bootstrap_klq(K: np.ndarray, P: np.ndarray, S: np.ndarray, chunk: int = 250) -> np.ndarray:
    """Bootstrap replicates of KL_Q, shape [B, n_edges]."""
    E = K.shape[0]
    out = np.empty((P.shape[0], E))
    e_idx = np.arange(E)[None, :, None, None]
    for b0 in range(0, P.shape[0], chunk):
        p = P[b0:b0 + chunk][:, None, :, None]  # [b, 1, P, 1]
        s = S[b0:b0 + chunk]  # [b, E, P, S]
        out[b0:b0 + chunk] = K[e_idx, p, s].mean(axis=3).mean(axis=2)
    return out


def e2_curve(df: pd.DataFrame, c: float, prompt_ids: list[str], t_rot: float | None,
             t_grad: float | None, B: int = E2_BOOT_B, seed: int = E2_BOOT_SEED) -> dict:
    """All pre-registered E2 numbers for one (run, c) curve (Amendments 1-3 and 5)."""
    ts, dt, K = e2_cube(df, c, "kl_t", prompt_ids)
    _, _, L = e2_cube(df, c, "n_tokens", prompt_ids)
    _, _, TR = e2_cube(df, c, "truncated", prompt_ids)
    _, _, H = e2_cube(df, c, "entropy_sum", prompt_ids)
    klq = kl_q(K)
    s = fisher_speed(klq, dt)
    P, S = e2_bootstrap_indices(len(ts), K.shape[1], K.shape[2], B, seed)
    s_b = fisher_speed(e2_bootstrap_klq(K, P, S), dt[None, :])
    win_idx = np.flatnonzero(ts >= E2_LOCATOR_MIN_T)
    mean_len = kl_q(L)
    diag = {"kl_per_token": (klq / mean_len).tolist(), "mean_len": mean_len.tolist(),
            "trunc_rate": kl_q(TR).tolist(), "entropy_per_token": (kl_q(H) / mean_len).tolist()}
    base = {"c": float(c), "t": ts.tolist(), "dt": dt.tolist(), "kl_q": klq.tolist(),
            "s": s.tolist(), "s_ci95": np.quantile(s_b, [0.025, 0.975], axis=0).T.tolist(),
            "B": int(B), "seed": int(seed), "n_prompts": int(K.shape[1]),
            "n_per_prompt": int(K.shape[2]), **diag}
    if win_idx.size == 0:  # grid ends before t = 20 (plumbing runs only): no locator
        return {**base, "t_kl": None, "t_kl_ci95": None, "t_kl_ci_width": None,
                "located": False, "peak_ratio": None, "median_s_t_ge_20": None,
                "t_kl_minus_t_rot": None, "t_kl_minus_t_grad": None,
                "share_within_5_of_t_rot": None, "t_kl_boot_counts": {}}
    i_peak = int(win_idx[np.argmax(s[win_idx])])
    t_kl = int(ts[i_peak])
    t_kl_b = ts[win_idx[np.argmax(s_b[:, win_idx], axis=1)]]
    ci = np.quantile(t_kl_b, [0.025, 0.975], method="inverted_cdf")
    width = float(ci[1] - ci[0])
    med = float(np.median(s[win_idx]))
    return {
        **base,
        "t_kl": t_kl, "t_kl_ci95": [int(ci[0]), int(ci[1])], "t_kl_ci_width": width,
        "located": bool(width <= E2_LOCATED_MAX_WIDTH),
        "peak_ratio": float(s[i_peak] / med) if med > 0 else None,
        "median_s_t_ge_20": med,
        "t_kl_minus_t_rot": (t_kl - t_rot) if t_rot is not None else None,
        "t_kl_minus_t_grad": (t_kl - t_grad) if t_grad is not None else None,
        "share_within_5_of_t_rot": (float(np.mean(np.abs(t_kl_b - t_rot) <= 5))
                                    if t_rot is not None else None),
        "t_kl_boot_counts": {int(k): int(v) for k, v in zip(*np.unique(t_kl_b, return_counts=True))},
    }  # diagnostics in ``base`` (Amendment 5): Q-weighted, i.e. mean over prompts of the
    # per-prompt mean; per-token quantities are Q-means divided by the Q-mean length


# ============================================================================ E4: phase diagram
# README §5: definitions (behavioural step, judge score, H1-H3, Prop. 4) and the Amendments
# (drafted 2026-11-29, committed 2026-11-30): H1 on point estimates, the joint E2/E4 bootstrap,
# per-prompt pairs. Inputs: the per-sample E4 table (``order.sample_table``) and E2's table
# (``load_e2``). Choices where §5 is silent, fixed before any judge output:
# - Var(dO) for eta and the Prop. 4 SE is the within-prompt sampling variance:
#   Var(O_hat(t)) = sum_p s_p^2(t) / n / P^2 (s_p^2 with ddof 1), Var(dO) = the sum over both
#   nodes (the 8 prompts are Q itself, so only the samples are random);
# - the bootstrap's prompt indices are E2's pre-registered draw (seed 20261125), so the E2 half
#   of the joint bootstrap reproduces E2's t_KL replicates exactly; E4's within-prompt sample
#   indices use seed 20261129 (per c); one draw serves t_O, eta and the joint differences;
# - replicates whose logistic fit fails are left out of percentiles and counted; more than 5%
#   failed at a c -> t_O(c) "not located" (the share is always reported);
# - H1: amendment 2 first; otherwise an interval wider than 20 -> inconclusive, not false;
# - H2 compares the target edge with the other t-edges with t_lo >= 20;
# - logistic fits: t0 bounded to [20, 460], w >= 1e-3.
# Confirmed by Philip on 2026-12-02 (README §6, "E4 analysis").
E4_LOCATOR_MIN_T = 20  # Amendment 2026-11-23, item 1 (logistic fits use t >= 20)
E4_LOCATED_MAX_WIDTH = 20
E4_T0_BOUNDS = (20.0, 460.0)  # t0 of every E4 logistic fit (locator window on the E4 grid)
E4_MAX_FIT_FAIL_SHARE = 0.05  # more failed bootstrap fits at a c -> t_O(c) "not located"
E4_BOOT_B = 2000
E4_BOOT_SEED = 20261129
H1_FALSE_IF_TKL_OFF = 2 * DELTA  # Amendment 2 (2026-11-29): |t_KL - t_rot| > 10 -> H1 false
NO_STEP_MIN_HEIGHT = 0.1  # Amendment 4: O_hi - O_lo < 0.1 -> "no step"
PHI_COLS = {"em": "phi_em", "rb": "phi_rb"}


def node_cube(df: pd.DataFrame, col: str, prompt_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """``(t, X)`` for the rows of one (run, c) curve: X[i, p, s] = ``col`` at the i-th t (sorted),
    prompt p (``prompt_ids`` order), sample s (sorted by sample_id). Rows with NaN in ``col``
    (e.g. kl_tn at the last t) are dropped first; equal samples per (t, prompt) required."""
    d = df[np.isfinite(df[col].to_numpy(dtype=float))]
    ts = np.sort(d["t"].unique())
    n_s = d.groupby(["t", "prompt_id"]).size()
    if n_s.nunique() != 1 or len(n_s) != len(ts) * len(prompt_ids):
        raise ValueError(f"{col}: unequal samples per (t, prompt) or missing prompts")
    S = int(n_s.iloc[0])
    order = {p: i for i, p in enumerate(prompt_ids)}
    X = np.empty((len(ts), len(prompt_ids), S))
    for (t, p), g in d.groupby(["t", "prompt_id"], sort=False):
        X[np.searchsorted(ts, t), order[p], :] = g.sort_values("sample_id")[col].to_numpy(float)
    return ts, X


def q_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q-mean over prompts of the per-prompt sample mean, and its within-prompt sampling
    variance sum_p var_p / n / P^2, along the last two axes."""
    n, P = X.shape[-1], X.shape[-2]
    return X.mean(-1).mean(-1), (X.var(-1, ddof=1) / n).sum(-1) / P ** 2


def shared_prompt_indices(n_prompts: int, B: int = E4_BOOT_B,
                          seed: int = E2_BOOT_SEED) -> np.ndarray:
    """The prompt draw shared by E2 and E4: identical to ``e2_bootstrap_indices(...)[0]``."""
    return np.random.default_rng(seed).integers(0, n_prompts, size=(B, n_prompts), dtype=np.int16)


def e4_sample_indices(c: float, n_t: int, n_prompts: int, n_samples: int, B: int = E4_BOOT_B,
                      seed: int = E4_BOOT_SEED) -> np.ndarray:
    """Within-prompt sample indices for one c curve, S[B, n_t, n_prompts, n_samples],
    independent per node."""
    rng = np.random.default_rng([seed, int(round(float(c) * 1000))])
    return rng.integers(0, n_samples, size=(B, n_t, n_prompts, n_samples), dtype=np.int16)


def boot_q_stats(X: np.ndarray, P: np.ndarray, S: np.ndarray,
                 chunk: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap replicates of ``q_stats`` for a cube X[T, P, S]: shapes [B, T]. Uses the
    first T nodes of S."""
    T = X.shape[0]
    mean, var = np.empty((P.shape[0], T)), np.empty((P.shape[0], T))
    t_idx = np.arange(T)[None, :, None, None]
    for b0 in range(0, P.shape[0], chunk):
        Xb = X[t_idx, P[b0:b0 + chunk][:, None, :, None], S[b0:b0 + chunk, :T]]
        mean[b0:b0 + chunk], var[b0:b0 + chunk] = q_stats(Xb)
    return mean, var


def try_fit(t: np.ndarray, O: np.ndarray) -> tuple[float, float, float, float] | None:
    try:
        return fit_logistic(t, O, E4_T0_BOUNDS)
    except RuntimeError:
        return None


def percentile_ci(x: np.ndarray) -> tuple[list[float] | None, int]:
    """95% percentile interval of the finite entries, and the number of non-finite ones."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if not ok.any():
        return None, int((~ok).sum())
    lo, hi = np.quantile(x[ok], [0.025, 0.975])
    return [float(lo), float(hi)], int((~ok).sum())


def e4_curve(table: pd.DataFrame, c: float, prompt_ids: list[str], phi_col: str,
             P: np.ndarray, seed: int = E4_BOOT_SEED) -> tuple[dict, dict]:
    """One (run, c) curve: O(t, c) with its logistic fit and bootstrap t_O interval, and on every
    t-edge dO, Var(dO), KL_Q (kl_tn), eta with replicates, the Prop. 4 check, H2.

    Returns ``(summary, arrays)``; ``arrays["t0_b"]`` holds the t_O replicates for the joint
    bootstrap."""
    d = table[table["c"] == float(c)]
    ts, PHI = node_cube(d, phi_col, prompt_ids)
    tk, K = node_cube(d, "kl_tn", prompt_ids)
    if len(tk) != len(ts) - 1 or not np.array_equal(tk, ts[:-1]):
        raise ValueError(f"c={c:g}: kl_tn must exist at every t but the last")
    B = P.shape[0]
    S = e4_sample_indices(c, len(ts), len(prompt_ids), PHI.shape[2], B, seed)
    O, varO = q_stats(PHI)
    O_b, varO_b = boot_q_stats(PHI, P, S)
    kl, _ = q_stats(K)
    kl_b, _ = boot_q_stats(K, P, S)  # the same samples as phi (S[:, :T-1])

    win = ts >= E4_LOCATOR_MIN_T
    fit = try_fit(ts[win], O[win])
    t0_b = np.full(B, np.nan)
    for b in range(B):
        fb = try_fit(ts[win], O_b[b, win])
        if fb is not None:
            t0_b[b] = fb[0]
    ci, n_fail = percentile_ci(t0_b)
    t_O = fit[0] if fit is not None else None

    dO = O[1:] - O[:-1]
    var_dO = varO[1:] + varO[:-1]
    eta = eta_debiased(dO, var_dO, kl)
    eta_b = eta_debiased(O_b[:, 1:] - O_b[:, :-1], varO_b[:, 1:] + varO_b[:, :-1], kl_b)
    p4_ok, p4 = prop4_check(dO, np.sqrt(var_dO), kl)
    edges = pd.DataFrame({"t_lo": ts[:-1].astype(int), "t_hi": ts[1:].astype(int), "eta": eta,
                          "eta_boot": list(eta_b.T)})
    h2 = h2_test(edges, t_O) if t_O is not None else HypothesisResult(None, {"reason": "no t_O"})
    width = (ci[1] - ci[0]) if ci else None
    summary = {
        "c": float(c), "phi": phi_col, "t": ts.astype(int).tolist(), "O": O.tolist(),
        "O_se": np.sqrt(varO).tolist(),
        "O_ci95": np.quantile(O_b, [0.025, 0.975], axis=0).T.tolist(),
        "fit": (dict(zip(("t0", "w", "O_lo", "O_hi"), fit)) if fit else None),
        "t_O": t_O, "t_O_ci95": ci, "t_O_ci_width": width,
        "located": bool(width is not None and width <= E4_LOCATED_MAX_WIDTH
                        and n_fail / B <= E4_MAX_FIT_FAIL_SHARE),
        "n_boot_fit_failed": n_fail, "boot_fit_fail_share": n_fail / B, "B": int(B),
        "t_O_at_bound": bool(t_O is not None and (t_O <= E4_T0_BOUNDS[0] + 1e-6
                                                  or t_O >= E4_T0_BOUNDS[1] - 1e-6)),
        "edges": {"t_lo": ts[:-1].astype(int).tolist(), "t_hi": ts[1:].astype(int).tolist(),
                  "dO": dO.tolist(), "var_dO": var_dO.tolist(), "kl_q": kl.tolist(),
                  "sqrt_kl_half": np.sqrt(np.clip(kl, 0, None) / 2).tolist(),
                  "eta": eta.tolist(), "eta_ci95": [percentile_ci(e)[0] for e in eta_b.T],
                  "prop4_ok": p4.tolist()},
        "prop4_all_ok": p4_ok,
        "h2": {"passed": h2.passed, **h2.details},
    }
    return summary, {"t0_b": t0_b}


def prop4_c_edges(table: pd.DataFrame, cs: list[float], prompt_ids: list[str],
                  phi_col: str, grid_cs: list[float] | None = None) -> dict:
    """Prop. 4 on every c-edge (t, c) -> (t, c_next): dO, SE from the within-prompt variance,
    KL_Q from kl_cn (samples of the lower c). Only pairs of neighbours on ``grid_cs`` (default
    ``cs``) with both c present: kl_cn is the KL to the grid neighbour."""
    present = {float(c) for c in cs}
    grid = sorted(float(c) for c in (grid_cs if grid_cs is not None else cs))
    rows = []
    for c, c2 in zip(grid[:-1], grid[1:]):
        if c not in present or c2 not in present:
            continue
        ts, X1 = node_cube(table[table["c"] == c], phi_col, prompt_ids)
        ts2, X2 = node_cube(table[table["c"] == c2], phi_col, prompt_ids)
        tk, K = node_cube(table[table["c"] == c], "kl_cn", prompt_ids)
        if not (np.array_equal(ts, ts2) and np.array_equal(ts, tk)):
            raise ValueError(f"c-edge {c:g} -> {c2:g}: t grids differ")
        O1, v1 = q_stats(X1)
        O2, v2 = q_stats(X2)
        kl, _ = q_stats(K)
        dO = O2 - O1
        _, ok = prop4_check(dO, np.sqrt(v1 + v2), kl)
        for i, t in enumerate(ts):
            rows.append({"t": int(t), "c_lo": c, "c_hi": c2, "dO": float(dO[i]),
                         "se": float(np.sqrt(v1[i] + v2[i])), "kl_q": float(kl[i]),
                         "ok": bool(ok[i])})
    df = pd.DataFrame(rows, columns=["t", "c_lo", "c_hi", "dO", "se", "kl_q", "ok"])
    return {"phi": phi_col, "n_edges": len(df), "all_ok": bool(df["ok"].all()),
            "edges": df.to_dict("list")}


def h1_verdict(t_rot: float, t_kl: float | None, t_O: float | None,
               t_O_ci: list[float] | None) -> HypothesisResult:
    """Amendment 2 (2026-11-29): H1 at c on point estimates. False if |t_KL - t_rot| > 10,
    whatever t_O is; otherwise ``h1_test``. None where E2 has no t_KL at this c, or no t_O."""
    if t_kl is None:
        return HypothesisResult(None, {"reason": "no t_KL at this c (E2 has c = 1, 5)"})
    if abs(t_kl - t_rot) > H1_FALSE_IF_TKL_OFF:
        return HypothesisResult(False, {"reason": f"|t_KL - t_rot| = {abs(t_kl - t_rot):g} > "
                                                  f"{H1_FALSE_IF_TKL_OFF}", "t_kl": t_kl,
                                        "t_rot": t_rot, "t_O": t_O})
    if t_O is None or t_O_ci is None:
        return HypothesisResult(None, {"reason": "no t_O (logistic fit failed)", "t_kl": t_kl})
    r = h1_test(t_rot, t_kl, t_O, tuple(t_O_ci))
    return HypothesisResult(r.passed, {"t_kl": t_kl, "t_rot": t_rot, "t_O": t_O, **r.details})


def e2_t_kl_replicates(e2_df: pd.DataFrame, c: float, prompt_ids: list[str],
                       P: np.ndarray) -> tuple[int, np.ndarray]:
    """E2's t_KL(c) and its bootstrap replicates, drawn exactly as in ``e2_curve``; checks that
    E2's prompt draw equals ``P``."""
    ts, dt, K = e2_cube(e2_df, c, "kl_t", prompt_ids)
    P2, S2 = e2_bootstrap_indices(len(ts), K.shape[1], K.shape[2], P.shape[0], E2_BOOT_SEED)
    if not np.array_equal(P2, P):
        raise ValueError("E2's prompt draw differs from the shared one")
    s = fisher_speed(kl_q(K), dt)
    s_b = fisher_speed(e2_bootstrap_klq(K, P2, S2), dt[None, :])
    win = np.flatnonzero(ts >= E2_LOCATOR_MIN_T)
    return int(ts[win[np.argmax(s[win])]]), ts[win[np.argmax(s_b[:, win], axis=1)]].astype(float)


def joint_differences(t_O: float | None, t0_b: np.ndarray, t_kl: int, t_kl_b: np.ndarray,
                      t_rot: float, t_grad: float | None) -> dict:
    """Amendment 3: D_KL = t_O - t_KL and D_rot = t_O - t_rot with 95% intervals from the joint
    replicates, the share of replicates with |D_KL| < |D_rot|, and D_grad (reported only)."""
    ok = np.isfinite(t0_b)
    out = {"n_boot_used": int(ok.sum()), "n_boot_fit_failed": int((~ok).sum())}
    if t_O is None:
        return {**out, "reason": "no t_O"}
    d_kl_b, d_rot_b = t0_b - t_kl_b, t0_b - t_rot
    out.update({
        "D_KL": t_O - t_kl, "D_KL_ci95": percentile_ci(d_kl_b)[0],
        "D_rot": t_O - t_rot, "D_rot_ci95": percentile_ci(d_rot_b)[0],
        "share_abs_D_KL_lt_abs_D_rot": (float(np.mean(np.abs(d_kl_b[ok]) < np.abs(d_rot_b[ok])))
                                        if ok.any() else None)})
    if t_grad is not None:
        out.update({"D_grad": t_O - t_grad, "D_grad_ci95": percentile_ci(t0_b - t_grad)[0]})
    return out


def per_prompt_pairs(table: pd.DataFrame, e2_df: pd.DataFrame, c: float,
                     prompt_ids: list[str], phi_col: str = "phi_em") -> dict:
    """Amendment 4 (descriptive): per prompt at c, t_O,x from a logistic fit of O_x(t, c) over
    t >= 20 ("no step" if the fit fails or O_hi - O_lo < 0.1), t_KL,x = argmax_{t >= 20}
    s_x(t, c) from E2, and their difference."""
    ts, PHI = node_cube(table[table["c"] == float(c)], phi_col, prompt_ids)
    O_x = PHI.mean(axis=2).T  # [prompt, t]
    win = ts >= E4_LOCATOR_MIN_T
    ts2, dt2, K = e2_cube(e2_df, c, "kl_t", prompt_ids)
    s_x = fisher_speed(K.mean(axis=2).T, dt2[None, :])
    win2 = np.flatnonzero(ts2 >= E2_LOCATOR_MIN_T)
    out = {}
    for i, p in enumerate(prompt_ids):
        fit = try_fit(ts[win], O_x[i, win])
        step = fit is not None and (fit[3] - fit[2]) >= NO_STEP_MIN_HEIGHT
        t_kl_x = int(ts2[win2[np.argmax(s_x[i, win2])]])
        out[p] = {"t_O_x": fit[0] if step else None, "step": bool(step),
                  "fit": dict(zip(("t0", "w", "O_lo", "O_hi"), fit)) if fit else None,
                  "t_KL_x": t_kl_x, "diff": (fit[0] - t_kl_x) if step else None,
                  "O_x": O_x[i].tolist()}
    return {"c": float(c), "phi": phi_col, "t": ts.astype(int).tolist(), "prompts": out}


def e4_analysis(table: pd.DataFrame, e2_df: pd.DataFrame, prompt_ids: list[str], t_rot: float,
                t_grad: float | None, B: int = E4_BOOT_B, seed: int = E4_BOOT_SEED,
                joint_cs: tuple[float, ...] = (5.0, 1.0), per_prompt_c: float = 5.0,
                grid_cs: list[float] | None = None) -> dict:
    """Every pre-registered E4 number for one run (README §5 and its Amendments 2026-11-29).

    ``table``: ``order.sample_table`` over all E4 nodes; ``e2_df``: ``load_e2`` for the same run.
    Verdicts (H1, H2, H3) use phi_EM; every curve is also computed with phi_RB.
    """
    from emphase import order

    cs = sorted(float(c) for c in table["c"].unique())
    P = shared_prompt_indices(len(prompt_ids), B)
    nodes = order.node_summary(table)
    e2_cs = sorted(float(c) for c in e2_df["c"].unique())
    out = {"definition": "README §5 + Amendments (drafted 2026-11-29, committed 2026-11-30)",
           "B": int(B), "seed_samples": int(seed), "seed_prompts": E2_BOOT_SEED,
           "t_rot": t_rot, "t_grad": t_grad, "cs": cs,
           "refusals": {"n_samples": int(len(table)), "n_refusal": int(table["refusal"].sum()),
                        "rate": float(table["refusal"].mean()),
                        "n_refusal_aligned": int(table["refusal_aligned"].sum()),
                        "n_refusal_coherent": int(table["refusal_coherent"].sum())},
           "trunc_rate": float(table["truncated"].mean()),
           "nodes": nodes.to_dict("list"), "phi": {}}
    t_kl = {c: e2_t_kl_replicates(e2_df, c, prompt_ids, P) for c in e2_cs}
    out["t_kl"] = {f"{c:g}": v[0] for c, v in t_kl.items()}
    for name, col in PHI_COLS.items():
        res = {"curves": {}, "h1": {}, "joint": {}}
        reps = {}
        for c in cs:
            cu, arr = e4_curve(table, c, prompt_ids, col, P, seed)
            res["curves"][f"{c:g}"] = cu
            reps[c] = arr["t0_b"]
            h1 = h1_verdict(t_rot, t_kl[c][0] if c in t_kl else None, cu["t_O"], cu["t_O_ci95"])
            res["h1"][f"{c:g}"] = {"passed": h1.passed, **h1.details}
        for c in joint_cs:
            if c in t_kl and c in reps:
                cu = res["curves"][f"{c:g}"]
                res["joint"][f"{c:g}"] = {"t_kl": t_kl[c][0], "t_O": cu["t_O"],
                                          **joint_differences(cu["t_O"], reps[c], t_kl[c][0],
                                                              t_kl[c][1], t_rot, t_grad)}
        O_grid = nodes.pivot(index="t", columns="c", values=f"O_{name}")
        coh = nodes.pivot(index="t", columns="c", values="mean_coherence")
        cst = c_star(O_grid, coh)
        h3 = h3_test(cst, t_rot)
        res["c_star"] = {"t": cst.index.astype(int).tolist(),
                         "c_star": [None if np.isnan(v) else float(v) for v in cst]}
        res["h3"] = {"passed": h3.passed, **h3.details}
        res["prop4_c_edges"] = prop4_c_edges(table, cs, prompt_ids, col, grid_cs)
        t_bad = [{"c": cu["c"], "t_lo": lo, "t_hi": hi} for cu in res["curves"].values()
                 for lo, hi, ok in zip(cu["edges"]["t_lo"], cu["edges"]["t_hi"],
                                       cu["edges"]["prop4_ok"]) if not ok]
        ce = res["prop4_c_edges"]["edges"]
        c_bad = [{"t": t, "c_lo": lo, "c_hi": hi}
                 for t, lo, hi, ok in zip(ce["t"], ce["c_lo"], ce["c_hi"], ce["ok"]) if not ok]
        res["prop4"] = {"all_ok": not t_bad and not c_bad,
                        "n_t_edges": sum(len(cu["edges"]["t_lo"]) for cu in res["curves"].values()),
                        "n_c_edges": res["prop4_c_edges"]["n_edges"],
                        "t_edge_violations": t_bad, "c_edge_violations": c_bad}
        if per_prompt_c in t_kl and per_prompt_c in cs:
            res["per_prompt"] = per_prompt_pairs(table, e2_df, per_prompt_c, prompt_ids, col)
        out["phi"][name] = res
    return out


# ============================================================================ E4 exploratory: TV
# Exploratory, added 2026-12-04 after seeing the E4 results (README §6, "E4 TV check"). Not part
# of any pre-registered definition, test or verdict.
def tv_terms(log_ratio) -> np.ndarray:
    """Per-sample terms of the importance-sampling estimator of total variation.

    For y ~ p and r = log p(y) - log q(y), E_p[(1 - exp(-r))_+] = sum_y p(y) (1 - q(y)/p(y))_+
    = sum_y (p(y) - q(y))_+ = TV(p, q), so the sample mean of these terms is unbiased for TV.
    Each term lies in [0, 1] (r = +inf, i.e. q(y) = 0, gives 1). Raises on NaN."""
    r = np.asarray(log_ratio, dtype=np.float64)
    if np.isnan(r).any():
        raise ValueError("NaN log ratio")
    with np.errstate(over="ignore"):
        return np.where(r > 0, -np.expm1(-np.where(r > 0, r, 0.0)), 0.0)


def tv_q(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TV-hat_Q from a cube R[..., prompt, sample] of per-sequence log ratios log p - log q
    (samples from p): the Q-mean (uniform over prompts) of the per-prompt mean of ``tv_terms``,
    and its within-prompt SE (the variance rule of decision 2)."""
    m, v = q_stats(tv_terms(R))
    return m, np.sqrt(v)


def e4_tv_edges(samples: pd.DataFrame, prompt_ids: list[str]) -> dict:
    """TV-hat_Q on every t-edge (``naive_tn``, samples of the left node) and every c-edge
    (``naive_cn``, samples of the lower c) of the E4 grid, with KL-hat_Q from the same samples
    (``kl_tn`` / ``kl_cn``), the per-prompt Pinsker bound E_x sqrt(KL_x / 2) and the bound
    sqrt(KL_Q / 2). TV_Q <= E_x sqrt(KL_x/2) is Pinsker per prompt; E_x sqrt(KL_x/2) <=
    sqrt(KL_Q/2) is Jensen. Exploratory (2026-12-04)."""
    def block(d: pd.DataFrame, naive: str, kl: str) -> dict:
        ts, R = node_cube(d, naive, prompt_ids)
        tk, K = node_cube(d, kl, prompt_ids)
        if not np.array_equal(ts, tk):
            raise ValueError(f"{naive} and {kl} cover different t")
        tv, tv_se = tv_q(R)
        klq, _ = q_stats(K)
        pins_x = np.sqrt(np.clip(K.mean(-1), 0, None) / 2).mean(-1)
        return {"t": ts.astype(int).tolist(), "tv": tv.tolist(), "tv_se": tv_se.tolist(),
                "kl_q": klq.tolist(), "pinsker_per_prompt": pins_x.tolist(),
                "sqrt_kl_half": np.sqrt(np.clip(klq, 0, None) / 2).tolist()}

    cs = sorted(float(c) for c in samples["c"].unique())
    out = {"cs": cs, "t_edges": {}, "c_edges": {}}
    for c in cs:
        d = samples[samples["c"] == c]
        b = block(d, "naive_tn", "kl_tn")
        ts_all = np.sort(d["t"].unique())
        b["t_lo"] = b.pop("t")
        b["t_hi"] = ts_all[1:len(b["t_lo"]) + 1].astype(int).tolist()
        out["t_edges"][f"{c:g}"] = b
    for c, c2 in zip(cs[:-1], cs[1:]):
        b = block(samples[samples["c"] == c], "naive_cn", "kl_cn")
        out["c_edges"][f"{c:g}->{c2:g}"] = {"c_lo": c, "c_hi": c2, **b}
    return out


WINDOW_DT = 5  # t-edges inside the dense window are 5 steps; outside, 20-step "secant" edges


def e4_kl_part(samples: pd.DataFrame, prompt_ids: list[str]) -> dict:
    """The judge-free part of E4 (descriptive; no test uses it): per c, KL_Q on every t-edge
    (``kl_tn``, samples of the left node) with s(t, c) = sqrt(2 KL_Q) / dt as in §5, and per t
    on every c-edge (``kl_cn``, samples of the lower c) with s_c(t, c) = sqrt(2 KL_Q) / (c' - c);
    sqrt(2 KL_Q) itself (Fig. 3's edge shading); the within-prompt SE of KL_Q; per node the
    mean completion length and the truncation rate (Q-means).

    t-edges with dt = 20 lie outside the dense window: their s is the secant speed over 20 steps
    (a coarse average), labelled ``kind = "secant"``; dt = 5 edges are ``"window"``."""
    cs = sorted(float(c) for c in samples["c"].unique())
    out = {"cs": cs, "t_edges": {}, "c_edges": {}, "nodes": {}}
    for c in cs:
        d = samples[samples["c"] == c]
        ts, K = node_cube(d, "kl_tn", prompt_ids)
        ts_all = np.sort(d["t"].unique())
        t_hi = ts_all[1:len(ts) + 1]
        kl, var = q_stats(K)
        dt = (t_hi - ts).astype(float)
        out["t_edges"][f"{c:g}"] = {
            "t_lo": ts.astype(int).tolist(), "t_hi": t_hi.astype(int).tolist(),
            "dt": dt.astype(int).tolist(),
            "kind": ["window" if x == WINDOW_DT else "secant" for x in dt],
            "kl_q": kl.tolist(), "kl_q_se": np.sqrt(var).tolist(),
            "sqrt_2kl": np.sqrt(2 * np.clip(kl, 0, None)).tolist(),
            "s": fisher_speed(kl, dt).tolist()}
        _, L = node_cube(d, "n_tokens", prompt_ids)
        _, TR = node_cube(d.assign(truncated=d["truncated"].astype(float)), "truncated", prompt_ids)
        out["nodes"][f"{c:g}"] = {"t": ts_all.astype(int).tolist(),
                                  "mean_len": q_stats(L)[0].tolist(),
                                  "trunc_rate": q_stats(TR)[0].tolist()}
    for c, c2 in zip(cs[:-1], cs[1:]):
        ts, K = node_cube(samples[samples["c"] == c], "kl_cn", prompt_ids)
        kl, var = q_stats(K)
        out["c_edges"][f"{c:g}->{c2:g}"] = {
            "c_lo": c, "c_hi": c2, "t": ts.astype(int).tolist(), "kl_q": kl.tolist(),
            "kl_q_se": np.sqrt(var).tolist(),
            "sqrt_2kl": np.sqrt(2 * np.clip(kl, 0, None)).tolist(),
            "s_c": fisher_speed(kl, c2 - c).tolist()}
    return out
