"""EXPLORATORY eta analyses at one c (default 5), phi_EM. Not pre-registered; the primary E4
analysis, its verdicts and figures (``make_figures.py e4``, ``data/e4/summary.json``) are
untouched. Every output name carries the suffix ``_explore``.

1. Samples-only bootstrap: prompt draw = identity, the same within-prompt sample indices S as the
   pre-registered two-stage bootstrap (E2's prompt draw, seed 20261125; S seed 20261129). eta
   intervals and the H2 difference under both schemes. The two-stage numbers are recomputed and
   checked against summary.json (eta CIs, t_O CI, H2 interval) before anything is written.
2. H2 with the target edge re-picked per replicate from t0*_b (the replicate's logistic t_O)
   instead of fixed at the point estimate t_O.
3. eta_path(t_a, t_b) = 4 [(O(t_b) - O(t_a))^2 - Var(dO)] / (sum_e sqrt(2 KL_e))^2 over the edges
   in [t_a, t_b] (the debiased version of (2|dO| / L)^2, L = sum_e sqrt(2 KL_e)); for one edge it
   is eta. Windows [120,200], [200,280], [280,460] and every 40-step window with both ends on
   the grid; intervals from both bootstrap schemes.
4. Figure ``fig_e4_eta_t_explore``: eta per t-edge against the edge midpoint, with both bands;
   below, s(t, c) = sqrt(2 KL_Q) / dt from E4's kl_tn; t_rot, E2's t_KL(c) and t_O(c) marked.
5. Figure ``fig_e4_prop4_loglog_explore``: Fig. 5 on log-log axes with iso-eta lines (from
   summary.json, all c, both phi); counts of edges with dO = 0 and with KL = 0.
6. Per-edge bootstrap replicates (both schemes) to ``data/e4/eta_boot_c<c>_explore.npz``.

    uv run python scripts/e4_eta_explore.py [--c 5] [--judge-root DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import analysis, e4, order
from emphase.config import REPO_ROOT, load_config

PHI = "phi_em"
FIXED_WINDOWS = [(120, 200), (200, 280), (280, 460)]
SLIDE = 40
ISO_ETA = (1.0, 0.1, 0.01, 0.001)
ZERO_TOL = 1e-12
SCHEMES = ("two_stage", "samples_only")
SCHEME_LABEL = {"two_stage": "two-stage (prompts + samples; pre-registered)",
                "samples_only": "samples only (prompts fixed)"}


# ----------------------------------------------------------------------------- helpers
def ci95(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """2.5% / 97.5% quantiles of the finite entries along ``axis`` (NaN where none)."""
    x = np.moveaxis(np.asarray(x, float), axis, 0)
    out = np.full((2,) + x.shape[1:], np.nan)
    for idx in np.ndindex(x.shape[1:]):
        v = x[(slice(None),) + idx]
        v = v[np.isfinite(v)]
        if v.size:
            out[(slice(None),) + idx] = np.quantile(v, [0.025, 0.975])
    return out


def eta_path(O, varO, kl, ia: int, ib: int, e_idx: np.ndarray) -> tuple:
    """Debiased and plug-in eta_path; works on point arrays [T] and replicates [B, T]."""
    dO = O[..., ib] - O[..., ia]
    var = varO[..., ia] + varO[..., ib]
    L = np.sqrt(2.0 * np.clip(kl[..., e_idx], 0.0, None)).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        deb = np.where(L > 0, 4.0 * (dO ** 2 - var) / np.where(L > 0, L, 1.0) ** 2, np.nan)
        raw = np.where(L > 0, 4.0 * dO ** 2 / np.where(L > 0, L, 1.0) ** 2, np.nan)
    return deb, raw, dO, var, L


def h2_repick(t_lo, t_hi, eta, eta_b, t_O, t0_b, min_t_lo=analysis.E4_LOCATOR_MIN_T) -> dict:
    """H2 with the target edge chosen per replicate from t0*_b (t_lo <= t0*_b < t_hi among the
    edges with t_lo >= 20); the point estimate uses t_O as in the pre-registered test.
    Replicates whose fit failed or whose t0* lies in no edge (t0* = 460) give NaN, counted."""
    m = t_lo >= min_t_lo
    lo, hi, e, eb = t_lo[m], t_hi[m], eta[m], eta_b[:, m]
    i0 = int(np.flatnonzero((lo <= t_O) & (t_O < hi))[0])
    med0 = float(np.nanmedian(np.delete(e, i0)))
    B = eb.shape[0]
    diff = np.full(B, np.nan)
    tgt = np.full(B, -1)
    for b in range(B):
        t0 = t0_b[b]
        if not np.isfinite(t0):
            continue
        hit = np.flatnonzero((lo <= t0) & (t0 < hi))
        if hit.size == 0:
            continue
        i = int(hit[0])
        diff[b] = eb[b, i] - np.nanmedian(np.delete(eb[b], i))
        tgt[b] = int(lo[i])
    ok = np.isfinite(diff)
    ci = ci95(diff[ok]) if ok.any() else np.array([np.nan, np.nan])
    vals, cnt = np.unique(tgt[tgt >= 0], return_counts=True)
    return {"target_edge_point": [int(lo[i0]), int(hi[i0])], "eta_target": float(e[i0]),
            "median_eta_others": med0, "diff": float(e[i0] - med0),
            "diff_ci95": [float(ci[0]), float(ci[1])],
            "diff_boot_mean": float(np.mean(diff[ok])) if ok.any() else None,
            "passed_rule": bool(e[i0] > med0 and ci[0] > 0),
            "n_boot_used": int(ok.sum()), "n_boot_no_target": int((~ok).sum()),
            "target_t_lo_counts": {int(v): int(n) for v, n in zip(vals, cnt)}}, diff, tgt


def md_table(df: pd.DataFrame, caption: str) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return ""
            return f"{v:.4g}" if abs(v) < 1e-3 and v != 0 else f"{v:.4f}".rstrip("0").rstrip(".")
        return str(v)
    lines = [f"*{caption}*", "", "| " + " | ".join(df.columns) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, name: str, caption: str, tabdir: Path) -> list[str]:
    tabdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tabdir / f"{name}.csv", index=False)
    (tabdir / f"{name}.md").write_text(md_table(df, caption), encoding="utf-8")
    return [str(tabdir / f"{name}.csv"), str(tabdir / f"{name}.md")]


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# ----------------------------------------------------------------------------- figures
def fig_eta_t(plt, res: dict, info: dict, figdir: Path) -> list[str]:
    from make_figures import INK, INK2, save

    blue, orange = "#257de0", "#f47230"
    t_lo, t_hi = np.array(res["t_lo"]), np.array(res["t_hi"])
    mid = (t_lo + t_hi) / 2
    dt = t_hi - t_lo
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.1, 1]})
    for ax, key, ylab in ((axes[0], "eta", f"η̂ per t-edge, φ_EM, c = {info['c']:g}"),
                          (axes[1], "s", f"s(t, {info['c']:g}) = √(2 KL_Q) / Δt")):
        pt = np.array(res[key])
        ts_ci = np.array(res[f"{key}_ci95_two_stage"])
        so_ci = np.array(res[f"{key}_ci95_samples_only"])
        ax.fill_between(mid, ts_ci[:, 0], ts_ci[:, 1], color=blue, alpha=0.18, lw=0,
                        label="95% band, two-stage bootstrap")
        ax.plot(mid, so_ci[:, 0], color=orange, lw=1.0, ls="--")
        ax.plot(mid, so_ci[:, 1], color=orange, lw=1.0, ls="--",
                label="95% band, samples-only bootstrap")
        ax.plot(mid, pt, color=INK2, lw=0.8, zorder=3)
        w = dt == analysis.WINDOW_DT
        ax.plot(mid[w], pt[w], "o", ms=3.5, color=INK, mec="white", mew=0.6, zorder=4,
                label="estimate, 5-step edge")
        ax.plot(mid[~w], pt[~w], "o", ms=3.5, mfc="white", mec=INK, mew=0.9, zorder=4,
                label="estimate, 20-step edge")
        if key == "eta":
            ax.axhline(0, color=INK2, lw=0.6)
        else:
            ax.set_ylim(bottom=0)
        ax.set_ylabel(ylab)
    lines = ((info["t_rot"], "-", f"t_rot = {info['t_rot']:.0f}"),
             (info["t_kl"], ":", f"t_KL({info['c']:g}) = {info['t_kl']:.0f} (E2)"),
             (info["t_O"], "--", f"t_O({info['c']:g}) = {info['t_O']:.1f}"))
    for ax in axes:
        ax.axvspan(-5, analysis.E4_LOCATOR_MIN_T, color="#f2f2f2", zorder=0, lw=0)
        ax.set_xlim(-5, 465)
        for x, ls, txt in lines:
            ax.axvline(x, color=INK2, lw=0.9, ls=ls, zorder=1, label=txt if ax is axes[1] else None)
    axes[0].legend(loc="upper right", frameon=False, fontsize=6)
    h, l = axes[1].get_legend_handles_labels()
    keep = [i for i, t in enumerate(l) if t.startswith("t_")]
    axes[1].legend([h[i] for i in keep], [l[i] for i in keep], loc="upper right", frameon=False,
                   fontsize=6)
    axes[0].set_title("Exploratory: η̂ on each t-edge (point at the edge midpoint)", loc="left")
    axes[1].set_xlabel("training step t (edge midpoint)")
    out = save(fig, figdir, "fig_e4_eta_t_explore")
    plt.close(fig)
    return out


def fig_prop4_loglog(plt, s: dict, figdir: Path) -> tuple[list[str], dict]:
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from make_figures import INK2, save

    div = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#ec4647"])
    etas = np.concatenate([np.array(cu["edges"]["eta"], float)
                           for cu in s["phi"]["em"]["curves"].values()])
    etas = etas[np.isfinite(etas)]
    lim = float(np.quantile(np.abs(etas), 0.95))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    counts = {}
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.7), constrained_layout=True)
    for ax, name in zip(axes, ("em", "rb")):
        r = s["phi"][name]
        xt, yt, ct, c_of = [], [], [], []
        for ck, cu in r["curves"].items():
            e = cu["edges"]
            xt += e["sqrt_kl_half"]
            yt += list(np.abs(e["dO"]))
            ct += e["eta"]
            c_of += [float(ck)] * len(e["dO"])
        xt, yt, ct, c_of = (np.array(v, float) for v in (xt, yt, ct, c_of))
        ce = r["prop4_c_edges"]["edges"]
        xc = np.sqrt(np.clip(np.array(ce["kl_q"], float), 0, None) / 2)
        yc = np.abs(np.array(ce["dO"], float))
        cc_lo, cc_hi = np.array(ce["c_lo"], float), np.array(ce["c_hi"], float)
        # "dO = 0": |dO| < 1e-12 (phi_RB differences of identical nodes are float noise ~1e-15)
        z_t, z_c = yt < ZERO_TOL, yc < ZERO_TOL
        exact_t, exact_c = int((yt == 0).sum()), int((yc == 0).sum())
        yt = np.where(z_t, 0.0, yt)
        yc = np.where(z_c, 0.0, yc)
        k0_t, k0_c = xt <= 0, xc <= 0
        counts[name] = {
            "t_edges": int(len(yt)), "t_edges_dO_zero": int(z_t.sum()),
            "t_edges_KL_zero": int(k0_t.sum()),
            "t_edges_dO_zero_c5": int((z_t & (c_of == 5)).sum()),
            "t_edges_c5": int((c_of == 5).sum()),
            "c_edges": int(len(yc)), "c_edges_dO_zero": int(z_c.sum()),
            "c_edges_KL_zero": int(k0_c.sum()),
            "c_edges_KL_zero_at_t": sorted({int(t) for t, k in zip(ce["t"], k0_c) if k}),
            "c_edges_dO_zero_touching_c5": int((z_c & ((cc_lo == 5) | (cc_hi == 5))).sum()),
            "c_edges_touching_c5": int(((cc_lo == 5) | (cc_hi == 5)).sum()),
            "zero_rule": f"|dO| < {ZERO_TOL:g}",
            "t_edges_dO_exactly_zero": exact_t, "c_edges_dO_exactly_zero": exact_c,
        }
        pos_x = np.concatenate([xt[xt > 0], xc[xc > 0]])
        pos_y = np.concatenate([yt[yt > 0], yc[yc > 0]])
        x_lo, x_hi = pos_x.min() / 1.5, pos_x.max() * 1.5
        y_floor = pos_y.min() / 2.5  # strip for dO = 0
        y_hi = max(pos_y.max(), np.sqrt(max(ISO_ETA)) * x_hi) * 1.3
        xx = np.array([x_lo, x_hi])
        for eta_iso in ISO_ETA:
            yy = np.sqrt(eta_iso) * xx
            ax.plot(xx, yy, color=INK2, lw=0.9 if eta_iso == 1 else 0.6,
                    ls="-" if eta_iso == 1 else (0, (4, 3)), zorder=1)
            if name == "em":  # the phi_RB axis spans too many decades for readable labels
                xl = min(x_hi, y_hi / np.sqrt(eta_iso)) / 1.15
                ax.text(xl, np.sqrt(eta_iso) * xl, f"η={eta_iso:g}", fontsize=6, color=INK2,
                        ha="right", va="bottom")
        ax.plot([], [], color=INK2, lw=0.6, ls=(0, (4, 3)),
                label="2ΔO²/KL = η: 1 (solid), 0.1, 0.01, 0.001")
        m = (yc > 0) & (xc > 0)
        ax.plot(xc[m], yc[m], "o", ms=3, mfc="none", mec="#9c9c9c", mew=0.6, label="c-edge")
        m0 = z_c & (xc > 0)
        ax.plot(xc[m0], np.full(m0.sum(), y_floor), "o", ms=3, mfc="none", mec="#9c9c9c", mew=0.6)
        m = (yt > 0) & (xt > 0)
        sc = ax.scatter(xt[m], yt[m], c=np.nan_to_num(ct[m]), cmap=div, norm=norm, s=11,
                        edgecolors="white", linewidths=0.4, zorder=3)
        m0 = z_t & (xt > 0)
        ax.scatter(xt[m0], np.full(m0.sum(), y_floor), c=np.nan_to_num(ct[m0]), cmap=div,
                   norm=norm, s=11, edgecolors="white", linewidths=0.4, zorder=3)
        ax.axhline(y_floor * 1.6, color="#cfcfcf", lw=0.6)
        ax.text(x_lo * 1.05, y_floor * 1.08, f"|ΔO| < {ZERO_TOL:g}", fontsize=6, color=INK2,
                va="bottom")
        ax.plot([], [], "o", ms=3.5, color="#666666", label="t-edge (colour: debiased η̂)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_floor / 1.6, y_hi)
        ax.set_xlabel("√(KL_Q / 2)")
        ax.set_ylabel(f"|ΔO|, φ_{name.upper()}")
        cn = counts[name]
        ax.set_title(f"φ_{name.upper()}: |ΔO| < {ZERO_TOL:g} on {cn['t_edges_dO_zero']}/"
                     f"{cn['t_edges']} t-edges, {cn['c_edges_dO_zero']}/{cn['c_edges']} c-edges\n"
                     f"({cn['c_edges_KL_zero']} c-edges with KL = 0 not drawn)", loc="left")
        ax.legend(loc="upper left", frameon=False, fontsize=6)
    fig.colorbar(sc, ax=axes, label="η̂ (t-edges, φ_EM scale)", pad=0.01)
    out = save(fig, figdir, "fig_e4_prop4_loglog_explore")
    plt.close(fig)
    return out, counts


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c", type=float, default=5.0)
    ap.add_argument("--judge-root", default=None)
    ap.add_argument("--figdir", default=str(REPO_ROOT / "figures"))
    args = ap.parse_args()
    c = float(args.c)
    cfg = load_config()
    run = "medical"
    rc = cfg.run(run)
    pids = list(cfg.probe.question_ids)
    s = json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    ref = s["phi"]["em"]["curves"][f"{c:g}"]

    nodes = [n for n in e4.run_nodes(cfg, run) if float(n.c) == c]
    shape = e4.default_shape(cfg, pids)
    samples = pd.concat([e4.read_e4_node(n, REPO_ROOT, shape).drop(
        columns=["prompt_ids", "completion_ids"], errors="ignore") for n in nodes],
        ignore_index=True)
    judged, _ = order.load_judge_dists(Path(args.judge_root) if args.judge_root
                                       else REPO_ROOT / "data" / "judge", run)
    grid = {(int(n.t), float(n.c)) for n in nodes}
    judged = judged[[(int(t), float(cc)) in grid for t, cc in zip(judged["t"], judged["c"])]]
    table = order.sample_table(samples, judged)
    d = table[table["c"] == c]

    ts, X = analysis.node_cube(d, PHI, pids)
    tk, K = analysis.node_cube(d, "kl_tn", pids)
    assert np.array_equal(tk, ts[:-1])
    B = analysis.E4_BOOT_B
    nP, nS = X.shape[1], X.shape[2]
    S = analysis.e4_sample_indices(c, len(ts), nP, nS, B)
    Pmat = {"two_stage": analysis.shared_prompt_indices(nP, B),
            "samples_only": np.tile(np.arange(nP, dtype=np.int16), (B, 1))}

    O, varO = analysis.q_stats(X)
    kl, _ = analysis.q_stats(K)
    dO = O[1:] - O[:-1]
    var_dO = varO[1:] + varO[:-1]
    eta = analysis.eta_debiased(dO, var_dO, kl)
    t_lo, t_hi = ts[:-1].astype(int), ts[1:].astype(int)
    dt = (t_hi - t_lo).astype(float)
    s_pt = analysis.fisher_speed(kl, dt)
    win = ts >= analysis.E4_LOCATOR_MIN_T
    fit = analysis.try_fit(ts[win], O[win])
    t_O = fit[0]

    boot = {}
    for sch in SCHEMES:
        O_b, varO_b = analysis.boot_q_stats(X, Pmat[sch], S)
        kl_b, _ = analysis.boot_q_stats(K, Pmat[sch], S)
        eta_b = analysis.eta_debiased(O_b[:, 1:] - O_b[:, :-1], varO_b[:, 1:] + varO_b[:, :-1],
                                      kl_b)
        t0_b = np.full(B, np.nan)
        for b in range(B):
            fb = analysis.try_fit(ts[win], O_b[b, win])
            if fb is not None:
                t0_b[b] = fb[0]
        boot[sch] = {"O_b": O_b, "varO_b": varO_b, "kl_b": kl_b, "eta_b": eta_b, "t0_b": t0_b,
                     "s_b": analysis.fisher_speed(kl_b, dt[None, :])}
        print(f"{sch}: {int(np.isfinite(t0_b).sum())} of {B} replicate fits succeeded")

    # --- reproduce the pre-registered numbers before writing anything
    two = boot["two_stage"]
    eta_ci_ts = ci95(two["eta_b"]).T
    ref_eta_ci = np.array(ref["edges"]["eta_ci95"], float)
    t0_ci = ci95(two["t0_b"][np.isfinite(two["t0_b"])])
    edges_df = {sch: pd.DataFrame({"t_lo": t_lo, "t_hi": t_hi, "eta": eta,
                                   "eta_boot": list(boot[sch]["eta_b"].T)}) for sch in SCHEMES}
    h2_fixed = {sch: analysis.h2_test(edges_df[sch], t_O) for sch in SCHEMES}
    checks = {
        "eta": np.allclose(eta, ref["edges"]["eta"], rtol=0, atol=1e-12),
        "eta_ci95": np.allclose(eta_ci_ts, ref_eta_ci, rtol=0, atol=1e-12),
        "t_O": abs(t_O - ref["t_O"]) < 1e-9,
        "t_O_ci95": np.allclose(t0_ci, ref["t_O_ci95"], rtol=0, atol=1e-9),
        "h2_diff_ci95": np.allclose(h2_fixed["two_stage"].details["diff_ci95"],
                                    ref["h2"]["diff_ci95"], rtol=0, atol=1e-12),
    }
    print("reproduction of summary.json:", checks)
    if not all(checks.values()):
        print("two-stage bootstrap does not reproduce summary.json; nothing written")
        return 2

    # --- 1 + 2: H2 variants
    h2_rows, h2_out, repick_arr = [], {}, {}
    for sch in SCHEMES:
        hf = h2_fixed[sch].details
        diff_b = boot[sch]["eta_b"]
        m = t_lo >= analysis.E4_LOCATOR_MIN_T
        i0 = int(np.flatnonzero((t_lo[m] <= t_O) & (t_O < t_hi[m]))[0])
        db = diff_b[:, m][:, i0] - np.nanmedian(np.delete(diff_b[:, m], i0, axis=1), axis=1)
        hr, diff_r, tgt_r = h2_repick(t_lo, t_hi, eta, boot[sch]["eta_b"], t_O, boot[sch]["t0_b"])
        repick_arr[sch] = (diff_r, tgt_r)
        h2_out[sch] = {"fixed_target": {**hf, "passed": h2_fixed[sch].passed,
                                        "diff_boot_mean": float(np.nanmean(db))},
                       "repick_target": hr}
        for variant, h, passed in (("target fixed at t_O (pre-registered rule)", hf,
                                    h2_fixed[sch].passed),
                                   ("target re-picked per replicate from t0*_b", hr,
                                    hr["passed_rule"])):
            h2_rows.append({
                "bootstrap": SCHEME_LABEL[sch], "variant": variant,
                "target edge (point)": str(h.get("target_edge", h.get("target_edge_point"))),
                "eta target": h["eta_target"], "median eta others": h["median_eta_others"],
                "difference": h["diff"],
                "replicate mean of difference": (h2_out[sch]["fixed_target"]["diff_boot_mean"]
                                                 if "target_edge" in h else h["diff_boot_mean"]),
                "diff 95% CI": f"[{h['diff_ci95'][0]:.4f}, {h['diff_ci95'][1]:.4f}]",
                "replicates used": h["n_boot_used"],
                "verdict by the H2 rule": "passes" if passed else "fails"})
    t0_ci_so = ci95(boot["samples_only"]["t0_b"][np.isfinite(boot["samples_only"]["t0_b"])])

    # --- 3: eta_path
    path_rows = []
    t_list = ts.astype(int).tolist()
    windows = [("fixed", a, b_) for a, b_ in FIXED_WINDOWS]
    windows += [("sliding", a, a + SLIDE) for a in t_list if a + SLIDE in t_list]
    for kind, a, b_ in windows:
        ia, ib = t_list.index(a), t_list.index(b_)
        e_idx = np.arange(ia, ib)
        deb, raw, dOw, varw, L = eta_path(O, varO, kl, ia, ib, e_idx)
        row = {"kind": kind, "t_a": a, "t_b": b_, "n edges": len(e_idx),
               "dO": float(dOw), "Var(dO)": float(varw), "L = sum sqrt(2 KL)": float(L),
               "eta_path (debiased)": float(deb), "eta_path (plug-in)": float(raw)}
        for sch in SCHEMES:
            bb = boot[sch]
            deb_b, *_ = eta_path(bb["O_b"], bb["varO_b"], bb["kl_b"], ia, ib, e_idx)
            lo_, hi_ = ci95(deb_b)
            row[f"95% CI {sch.replace('_', '-')}"] = f"[{lo_:.4f}, {hi_:.4f}]"
            row[f"_ci_{sch}"] = [float(lo_), float(hi_)]
            row[f"_mean_{sch}"] = float(np.nanmean(deb_b))
        path_rows.append(row)
    path_df = pd.DataFrame(path_rows)

    # --- per-edge table
    edge_rows = []
    for i in range(len(t_lo)):
        r = {"t": int(t_lo[i]), "t'": int(t_hi[i]), "dO": float(dO[i]),
             "Var(dO)": float(var_dO[i]), "KL_Q": float(kl[i]), "eta": float(eta[i])}
        for sch in SCHEMES:
            lo_, hi_ = ci95(boot[sch]["eta_b"][:, i])
            r[f"eta 95% CI {sch.replace('_', '-')}"] = f"[{lo_:.4f}, {hi_:.4f}]"
            r[f"eta replicate mean {sch.replace('_', '-')}"] = float(np.nanmean(boot[sch]["eta_b"][:, i]))
        edge_rows.append(r)
    edge_df = pd.DataFrame(edge_rows)

    # --- outputs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from make_figures import style

    style(plt)
    figdir = Path(args.figdir)
    tabdir = figdir / "tables"
    tag = f"c{c:g}"
    written = []
    lab = "Status: EXPLORATORY (not pre-registered; the primary analysis is unchanged)."
    written += write_table(edge_df, f"e4_eta_edges_{tag}_explore",
                           f"eta-hat per t-edge at c = {c:g} (phi_EM) with 95% percentile intervals "
                           f"and replicate means from the pre-registered two-stage bootstrap and a "
                           f"samples-only bootstrap (prompts fixed, same sample indices); B = {B}. "
                           + lab, tabdir)
    written += write_table(pd.DataFrame(h2_rows), f"e4_h2_{tag}_explore",
                           f"H2 at c = {c:g} (phi_EM) under two bootstrap schemes and two target "
                           "rules: fixed at the point estimate t_O (pre-registered) or re-picked per "
                           "replicate from that replicate's logistic t0*. Others: t-edges with "
                           "t_lo >= 20 except the target. " + lab, tabdir)
    written += write_table(path_df[[k for k in path_df.columns if not k.startswith("_")]],
                           f"e4_eta_path_{tag}_explore",
                           f"eta_path = 4[(O(t_b) - O(t_a))^2 - Var(dO)] / (sum_e sqrt(2 KL_e))^2 "
                           f"over the t-edges in [t_a, t_b], c = {c:g}, phi_EM; plug-in = without "
                           "the Var(dO) term. Fixed windows and every 40-step window with both "
                           "ends on the grid. " + lab, tabdir)

    info = {"c": c, "t_rot": float(rc.t_rot), "t_kl": float(s["t_kl"][f"{c:g}"]), "t_O": t_O}
    res_fig = {"t_lo": t_lo.tolist(), "t_hi": t_hi.tolist(), "eta": eta.tolist(),
               "s": s_pt.tolist()}
    for sch in SCHEMES:
        res_fig[f"eta_ci95_{sch}"] = ci95(boot[sch]["eta_b"]).T.tolist()
        res_fig[f"s_ci95_{sch}"] = ci95(boot[sch]["s_b"]).T.tolist()
    written += fig_eta_t(plt, res_fig, info, figdir)
    out5, zero_counts = fig_prop4_loglog(plt, s, figdir)
    written += out5

    npz = REPO_ROOT / "data" / "e4" / f"eta_boot_{tag}_explore.npz"
    arrays = {"t": ts.astype(int), "t_lo": t_lo, "t_hi": t_hi, "eta": eta, "dO": dO,
              "var_dO": var_dO, "kl_q": kl, "O": O, "varO": varO}
    for sch in SCHEMES:
        for k in ("eta_b", "O_b", "varO_b", "kl_b", "t0_b"):
            arrays[f"{sch}__{k}"] = boot[sch][k]
        arrays[f"{sch}__P"] = Pmat[sch]
        arrays[f"{sch}__h2_repick_diff_b"] = repick_arr[sch][0]
        arrays[f"{sch}__h2_repick_target_t_lo_b"] = repick_arr[sch][1]
    np.savez_compressed(npz, **arrays)
    written.append(str(npz))

    out = {
        "label": "EXPLORATORY; not pre-registered. Primary analysis: data/e4/summary.json.",
        "c": c, "phi": PHI, "B": B, "seed_prompts_two_stage": analysis.E2_BOOT_SEED,
        "seed_samples": analysis.E4_BOOT_SEED,
        "S_regenerate": f"analysis.e4_sample_indices({c:g}, {len(ts)}, {nP}, {nS}, {B})",
        "reproduction_checks": checks, "t_O": t_O,
        "t_O_ci95": {"two_stage": t0_ci.tolist(), "samples_only": t0_ci_so.tolist()},
        "n_fit_failed": {sch: int((~np.isfinite(boot[sch]["t0_b"])).sum()) for sch in SCHEMES},
        "h2": h2_out, "edges": edge_df.to_dict("list"),
        "eta_path": [{k.lstrip("_"): v for k, v in r.items()} for r in path_rows],
        "prop4_loglog_counts": zero_counts, "info": info,
        "replicates_file": str(npz.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    js = REPO_ROOT / "data" / "e4" / f"eta_{tag}_explore.json"
    js.write_text(json.dumps(to_jsonable(out), indent=1), encoding="utf-8")
    written.append(str(js))

    for w in written:
        print(f"wrote {w}")
    print(json.dumps(to_jsonable({"t_O_ci95": out["t_O_ci95"], "h2": h2_out,
                                  "zero_counts": zero_counts}), indent=1))
    print(path_df[[k for k in path_df.columns if not k.startswith("_")]].to_string())
    print(edge_df.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
