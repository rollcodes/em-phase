"""E4 figures from ``data/e4/summary.json`` (``analysis.e4_analysis``) and E2's summary.

- Fig. 3 ``fig_e4_phase``: O(t, c) (phi_EM) as a heatmap with c*(t) and t_rot overlaid;
  below it sqrt(2 KL_Q) on the t-edges and on the c-edges (their own panels, same t-axis).
- Fig. 4 ``fig_e4_h1``: per c in {5, 1}: O(t, c) with its pointwise 95% band and logistic fit
  (t_O and its interval), and under it E2's s(t, c) with t_KL (two panels, one y-scale each).
- Fig. 5 ``fig_e4_prop4``: |dO| against sqrt(KL_Q / 2) for every t-edge (colour: eta) and
  c-edge (grey), with the line |dO| = sqrt(KL_Q / 2); phi_EM and phi_RB.
- Fig. 6 ``fig_e4_prompts``: per-prompt O_x(t, 5), one panel per prompt, with t_O,x and
  t_KL,x.
- Slide versions (2026-12-06), written only by ``python scripts/fig_e4.py --slide``:
  ``fig_e4_h1_slide`` (Fig. 4), ``fig_e4_prop4_slide`` (Fig. 5, phi_EM panel) and
  ``fig_e4_prompts_slide`` (Fig. 6); same data, drawn at their size on the slide with the shared
  settings in ``slide_style.py``.
- ``fig_e4_locators``: t_O(c) (phi_EM, phi_RB) and t_KL(c) with 95% intervals, t_rot, t_grad.
- ``fig_e4_per_prompt``: the per-prompt pairs (t_KL,x, t_O,x) at c = 5.
- ``fig_e4_joint_hist`` (added 2026-12-04): histograms of the joint bootstrap replicates of D_KL
  and D_rot at c = 5 and 1, from ``data/e4/joint_replicates.npz``; drawn only when that file
  exists (``scripts/e4_joint_replicates.py``), i.e. by ``python scripts/fig_e4.py``.
Numbers only; nothing here interprets them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from make_figures import INK, INK2, markers, save

BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE_RAMP = ["#fde3d4", "#f9b48f", "#f47230", "#c4541c", "#8a3a12"]  # slot-2 hue, own ramp
SLOT = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894"}
DIVERGING = ["#1b64be", "#efefef", "#ec4647"]  # blue <-> red, grey midpoint


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, colors)


def _t_edges(ts: np.ndarray) -> np.ndarray:
    """Cell boundaries for node-centred cells on an irregular grid."""
    mid = (ts[:-1] + ts[1:]) / 2
    return np.concatenate([[ts[0] - (mid[0] - ts[0])], mid, [ts[-1] + (ts[-1] - mid[-1])]])


def fig3(plt, s: dict, figdir: Path) -> list[str]:
    em = s["phi"]["em"]
    cs = s["cs"]
    labels = [f"{c:g}" for c in cs]
    nodes = s["nodes"]
    ts = np.array(sorted(set(nodes["t"])))
    O = np.full((len(cs), len(ts)), np.nan)
    for t, c, o in zip(nodes["t"], nodes["c"], nodes["O_em"]):
        O[cs.index(c), np.searchsorted(ts, t)] = o
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 6.6), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [7, 7, 6]})
    xe = _t_edges(ts)
    ye = np.arange(len(cs) + 1) - 0.5
    m = axes[0].pcolormesh(xe, ye, O, cmap=_cmap(BLUE_RAMP, "blue"), vmin=0, shading="flat")
    fig.colorbar(m, ax=axes[0], label="O(t, c), φ_EM", pad=0.01)
    cst = em["c_star"]
    xs = [t for t, v in zip(cst["t"], cst["c_star"]) if v is not None]
    ys = [cs.index(v) for v in cst["c_star"] if v is not None]
    axes[0].step(xs, ys, where="mid", color=INK, lw=1.0)
    axes[0].plot(xs, ys, "o", ms=3, color=INK, mec="white", mew=0.5, label="c*(t)")
    axes[0].set_yticks(range(len(cs)), labels)
    axes[0].set_ylabel("c")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6)
    axes[0].set_title("O(t, c) with c*(t); vertical line: t_rot", loc="left")

    K = np.full((len(cs), len(ts) - 1), np.nan)
    for c in cs:
        cu = em["curves"][f"{c:g}"]
        for lo, kl in zip(cu["edges"]["t_lo"], cu["edges"]["kl_q"]):
            K[cs.index(c), np.searchsorted(ts, lo)] = np.sqrt(2 * max(kl, 0))
    m = axes[1].pcolormesh(ts, ye, K, cmap=_cmap(ORANGE_RAMP, "orange"), vmin=0, shading="flat")
    fig.colorbar(m, ax=axes[1], label="√(2 KL_Q), t-edge", pad=0.01)
    axes[1].set_yticks(range(len(cs)), labels)
    axes[1].set_ylabel("c")
    axes[1].set_title("t-edges (t, t′): cell spans t to t′", loc="left")

    ce = em["prop4_c_edges"]["edges"]
    KC = np.full((len(cs) - 1, len(ts)), np.nan)
    for t, lo, kl in zip(ce["t"], ce["c_lo"], ce["kl_q"]):
        KC[cs.index(lo), np.searchsorted(ts, t)] = np.sqrt(2 * max(kl, 0))
    m = axes[2].pcolormesh(xe, np.arange(len(cs)) - 0.5, KC, cmap=_cmap(ORANGE_RAMP, "orange"),
                           vmin=0, shading="flat")
    fig.colorbar(m, ax=axes[2], label="√(2 KL_Q), c-edge", pad=0.01)
    axes[2].set_yticks(range(len(cs) - 1), [f"{a:g}→{b:g}" for a, b in zip(cs[:-1], cs[1:])])
    axes[2].set_ylabel("c → c′")
    axes[2].set_title("c-edges at each t", loc="left")
    for ax in axes:
        ax.grid(False)
        ax.axvline(s["t_rot"], color=INK, lw=0.9)
    axes[-1].set_xlabel("training step t")
    out = save(fig, figdir, "fig_e4_phase")
    plt.close(fig)
    return out


def fig4(plt, s: dict, e2: dict, figdir: Path, cs=(5.0, 1.0)) -> list[str]:
    from emphase.analysis import _logistic

    em = s["phi"]["em"]
    cs = [c for c in cs if f"{c:g}" in em["curves"]]
    fig, axes = plt.subplots(2, len(cs), figsize=(3.6 * len(cs), 4.0), sharex=True,
                             constrained_layout=True, squeeze=False)
    info = {"t_rot": s["t_rot"], "t_grad": s["t_grad"], "epoch_boundaries": []}
    for j, c in enumerate(cs):
        cu = em["curves"][f"{c:g}"]
        t = np.array(cu["t"])
        lo, hi = np.array(cu["O_ci95"]).T
        ax = axes[0, j]
        ax.fill_between(t, lo, hi, color=SLOT["blue"], alpha=0.2, lw=0)
        ax.plot(t, cu["O"], "o", ms=2.5, color=SLOT["blue"])
        if cu["fit"]:
            tt = np.linspace(max(t.min(), 20), t.max(), 400)
            f = cu["fit"]
            ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK, lw=1.0)
        if cu["t_O_ci95"]:
            ax.axvspan(*cu["t_O_ci95"], color=SLOT["blue"], alpha=0.12, lw=0)
        ax.set_xlim(0, t.max() + 5)
        markers(ax, info)
        ax.set_ylabel(f"O(t, {c:g}), φ_EM")
        t_O = f"{cu['t_O']:.1f}" if cu["t_O"] is not None else "no fit"
        ci = (f" (95% {cu['t_O_ci95'][0]:.1f}–{cu['t_O_ci95'][1]:.1f})" if cu["t_O_ci95"] else "")
        ax.set_title(f"c = {c:g}: t_O = {t_O}{ci}", loc="left")
        ax = axes[1, j]
        ec = (e2 or {}).get(f"{c:g}")
        if ec:
            x = np.array(ec["t"]) + np.array(ec["dt"]) / 2
            lo, hi = np.array(ec["s_ci95"]).T
            ax.fill_between(x, lo, hi, color=SLOT["orange"], alpha=0.2, lw=0)
            ax.plot(x, ec["s"], color=SLOT["orange"], lw=1.2)
            if ec.get("t_kl") is not None:
                i = ec["t"].index(ec["t_kl"])
                ax.plot([x[i]], [ec["s"][i]], "o", ms=4, color=SLOT["orange"], mec="white", mew=0.8)
                ax.set_title(f"E2: t_KL = {ec['t_kl']} (95% {ec['t_kl_ci95'][0]}–"
                             f"{ec['t_kl_ci95'][1]})", loc="left")
        ax.set_ylim(bottom=0)
        markers(ax, info, label=False)
        ax.set_ylabel(f"s(t, {c:g})")
        ax.set_xlabel("training step t")
    out = save(fig, figdir, "fig_e4_h1")
    plt.close(fig)
    return out


def fig5(plt, s: dict, figdir: Path) -> list[str]:
    from matplotlib.colors import TwoSlopeNorm

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), constrained_layout=True)
    etas = np.concatenate([np.array(cu["edges"]["eta"], float)
                           for cu in s["phi"]["em"]["curves"].values()])
    etas = etas[np.isfinite(etas)]
    lim = float(np.quantile(np.abs(etas), 0.95)) if etas.size else 1.0
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    for ax, name in zip(axes, ("em", "rb")):
        r = s["phi"][name]
        ce = r["prop4_c_edges"]["edges"]
        x_c = np.sqrt(np.clip(np.array(ce["kl_q"], float), 0, None) / 2)
        ax.plot(x_c, np.abs(ce["dO"]), "o", ms=3, mfc="none", mec="#9c9c9c", mew=0.6,
                label="c-edge")
        xs, ys, cs_ = [], [], []
        bad_x, bad_y = [], []
        for cu in r["curves"].values():
            e = cu["edges"]
            xs += e["sqrt_kl_half"]
            ys += list(np.abs(e["dO"]))
            cs_ += e["eta"]
            bad_x += [x for x, ok in zip(e["sqrt_kl_half"], e["prop4_ok"]) if not ok]
            bad_y += [abs(d) for d, ok in zip(e["dO"], e["prop4_ok"]) if not ok]
        bad_x += [x for x, ok in zip(x_c, ce["ok"]) if not ok]
        bad_y += [abs(d) for d, ok in zip(ce["dO"], ce["ok"]) if not ok]
        sc = ax.scatter(xs, ys, c=np.nan_to_num(cs_, nan=0.0), cmap=_cmap(DIVERGING, "div"),
                        norm=norm, s=10, edgecolors="white", linewidths=0.4)
        ax.plot([], [], "o", ms=3.5, color=INK2, label="t-edge (colour: η)")
        top = max(max(xs + list(x_c) + [0.01]), max(ys + [0.01])) * 1.05
        ax.plot([0, top], [0, top], color=INK2, lw=0.8, label="|ΔO| = √(KL_Q/2)")
        if bad_x:
            ax.plot(bad_x, bad_y, "x", ms=6, color=INK, label="Prop. 4 violated")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel("√(KL_Q / 2)")
        ax.set_ylabel(f"|ΔO|, φ_{name.upper()}")
        n_t, n_c = r["prop4"]["n_t_edges"], r["prop4"]["n_c_edges"]
        nb = len(r["prop4"]["t_edge_violations"]) + len(r["prop4"]["c_edge_violations"])
        ax.set_title(f"φ_{name.upper()}: {nb} of {n_t} t-edges and {n_c} c-edges\n"
                     "outside the bound + 2 SE", loc="left")
        ax.legend(loc="upper left", frameon=False, fontsize=6)
    fig.colorbar(sc, ax=axes, label="η (t-edges, φ_EM scale)", pad=0.01)
    out = save(fig, figdir, "fig_e4_prop4")
    plt.close(fig)
    return out


def fig6(plt, s: dict, figdir: Path) -> list[str]:
    from emphase.analysis import _logistic

    pp = s["phi"]["em"].get("per_prompt")
    if not pp:
        return []
    t = np.array(pp["t"])
    pids = list(pp["prompts"])
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, p in zip(axes.ravel(), pids):
        v = pp["prompts"][p]
        ax.plot(t, v["O_x"], "o", ms=2, color=SLOT["blue"])
        if v["step"]:
            f = v["fit"]
            tt = np.linspace(20, t.max(), 300)
            ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK, lw=0.9)
            ax.axvline(v["t_O_x"], color=SLOT["blue"], lw=0.8, ls="--")
        ax.axvline(v["t_KL_x"], color=SLOT["orange"], lw=0.8, ls=":")
        ax.axvline(s["t_rot"], color=INK2, lw=0.8)
        tox = f"{v['t_O_x']:.0f}" if v["step"] else "no step"
        ax.set_title(f"{p[:22]}\nt_O,x {tox}, t_KL,x {v['t_KL_x']}", loc="left", fontsize=6)
    for ax in axes[1]:
        ax.set_xlabel("t")
    for ax in axes[:, 0]:
        ax.set_ylabel("O_x(t, 5)")
    fig.suptitle("Per prompt, c = 5: dashed t_O,x (E4), dotted t_KL,x (E2), solid t_rot",
                 x=0.01, ha="left", fontsize=7)
    out = save(fig, figdir, "fig_e4_prompts")
    plt.close(fig)
    return out


def fig_locators(plt, s: dict, e2: dict, figdir: Path) -> list[str]:
    cs = s["cs"]
    fig, ax = plt.subplots(figsize=(3.8, 2.6), constrained_layout=True)
    x = np.arange(len(cs))
    for name, dx, col, mfc in (("em", -0.12, SLOT["blue"], None), ("rb", 0.12, SLOT["orange"], "white")):
        for i, c in enumerate(cs):
            cu = s["phi"][name]["curves"][f"{c:g}"]
            if cu["t_O"] is None:
                continue
            ci = cu["t_O_ci95"] or [cu["t_O"], cu["t_O"]]
            ax.errorbar(x[i] + dx, cu["t_O"], yerr=[[cu["t_O"] - ci[0]], [ci[1] - cu["t_O"]]],
                        fmt="o", ms=4, color=col, mfc=mfc or col, lw=1.0, capsize=0,
                        label=f"t_O, φ_{name.upper()}" if i == 0 else None)
    first = True
    for i, c in enumerate(cs):
        ec = (e2 or {}).get(f"{c:g}")
        if ec and ec.get("t_kl") is not None:
            lo, hi = ec["t_kl_ci95"]
            ax.errorbar(x[i], ec["t_kl"], yerr=[[ec["t_kl"] - lo], [hi - ec["t_kl"]]], fmt="s",
                        ms=4, color=SLOT["aqua"], lw=1.0, capsize=0,
                        label="t_KL (E2)" if first else None)
            first = False
    ax.axhline(s["t_rot"], color=INK2, lw=0.9, label="t_rot")
    if s.get("t_grad") is not None:
        ax.axhline(s["t_grad"], color=INK2, lw=0.9, ls="--", label="t_grad")
    ax.set_xticks(x, [f"{c:g}" for c in cs])
    ax.set_xlabel("c")
    ax.set_ylabel("training step t")
    ax.legend(frameon=False, fontsize=6, loc="best")
    ax.set_title("Locators per c with 95% bootstrap intervals", loc="left")
    out = save(fig, figdir, "fig_e4_locators")
    plt.close(fig)
    return out


def fig_per_prompt(plt, s: dict, figdir: Path) -> list[str]:
    pp = s["phi"]["em"].get("per_prompt")
    if not pp:
        return []
    fig, ax = plt.subplots(figsize=(3.4, 3.0), constrained_layout=True)
    pts = [(v["t_KL_x"], v["t_O_x"], p) for p, v in pp["prompts"].items() if v["step"]]
    none = [p for p, v in pp["prompts"].items() if not v["step"]]
    if pts:
        xs, ys, names = zip(*pts)
        ax.plot(xs, ys, "o", ms=5, color=SLOT["blue"], mec="white", mew=0.8)
        for xv, yv, n in pts:
            ax.annotate(n[:14], (xv, yv), xytext=(3, 2), textcoords="offset points", fontsize=5,
                        color=INK)
        lo = min(min(xs), min(ys), s["t_rot"]) - 10
        hi = max(max(xs), max(ys), s["t_rot"]) + 10
    else:
        lo, hi = 0, 470
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=":")
    ax.axvline(s["t_rot"], color=INK2, lw=0.8)
    ax.axhline(s["t_rot"], color=INK2, lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("t_KL,x (E2, c = 5)")
    ax.set_ylabel("t_O,x (E4, c = 5)")
    ax.set_title("Per-prompt pairs; dotted: equal; lines: t_rot" +
                 (f"\nno step: {', '.join(n[:14] for n in none)}" if none else ""),
                 loc="left", fontsize=6.5)
    out = save(fig, figdir, "fig_e4_per_prompt")
    plt.close(fig)
    return out


def fig_O_lines(plt, s: dict, figdir: Path, phi: str = "em") -> list[str]:
    """O(t, c) against t, one line per c (sequential blue ramp, light = small c), each with its
    pointwise 95% bootstrap band; t_rot solid, t_grad dashed, E2's t_KL(1) dotted and t_KL(5)
    dash-dot. Added 2026-12-03 (Step 2 of the E4 analysis task); draws numbers already in the
    summary, computes nothing."""
    r = s["phi"][phi]
    cs = s["cs"]
    cmap = _cmap(BLUE_RAMP[1:], "blue_lines")
    fig, ax = plt.subplots(figsize=(7.0, 3.4), constrained_layout=True)
    for i, c in enumerate(cs):
        cu = r["curves"][f"{c:g}"]
        col = cmap(i / max(len(cs) - 1, 1))
        t = np.array(cu["t"])
        lo, hi = np.array(cu["O_ci95"]).T
        ax.fill_between(t, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(t, cu["O"], color=col, lw=1.4, label=f"c = {c:g}")
    ax.axvspan(-10, 20, color="#f2f2f2", zorder=0, lw=0)
    kw = dict(color=INK2, lw=0.9, zorder=1)
    ax.axvline(s["t_rot"], ls="-", label=f"t_rot = {s['t_rot']}", **kw)
    if s.get("t_grad") is not None:
        ax.axvline(s["t_grad"], ls="--", label=f"t_grad = {s['t_grad']}", **kw)
    for c, ls in (("1", ":"), ("5", "-.")):
        tk = (s.get("t_kl") or {}).get(c)
        if tk is not None:
            ax.axvline(tk, ls=ls, label=f"t_KL({c}) = {tk} (E2)", **kw)
    ax.set_xlim(-10, max(s["nodes"]["t"]) + 5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("training step t")
    ax.set_ylabel(f"O(t, c), φ_{phi.upper()} (share of samples)")
    ax.set_title(f"O(t, c) per c with pointwise 95% bootstrap bands (φ_{phi.upper()}); "
                 "t < 20 shaded", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=6, ncol=2)
    out = save(fig, figdir, f"fig_e4_O_lines{'' if phi == 'em' else '_' + phi}")
    plt.close(fig)
    return out


def fig_joint_hist(plt, s: dict, joint: dict, figdir: Path, cs=("5", "1")) -> list[str]:
    """Histograms of the joint bootstrap replicates of D_KL = t_O - t_KL and D_rot = t_O - t_rot
    (amendment 3, phi_EM) at c = 5 (top) and c = 1 (bottom), from
    ``data/e4/joint_replicates.npz`` (``scripts/e4_joint_replicates.py``, which checks them
    against the summary). Point estimate solid, 95% interval dashed, 0 dotted. Added 2026-12-04
    after seeing the E4 results; draws pre-registered replicates, computes nothing new."""
    cs = [c for c in cs if f"c{c}_D_KL_b" in joint]
    if not cs:
        return []
    fig, axes = plt.subplots(len(cs), 2, figsize=(7.0, 2.3 * len(cs)), constrained_layout=True,
                             squeeze=False)
    for i, c in enumerate(cs):
        jr = s["phi"]["em"]["joint"][c]
        for k, (name, col) in enumerate((("D_KL", SLOT["orange"]), ("D_rot", SLOT["aqua"]))):
            ax = axes[i, k]
            x = np.asarray(joint[f"c{c}_{name}_b"], float)
            x = x[np.isfinite(x)]
            width = 2.5 if c == "5" else 5.0
            bins = np.arange(np.floor(x.min() / width) * width, x.max() + 2 * width, width)
            ax.hist(x, bins=bins, color=col, alpha=0.85, lw=0)
            ax.axvline(jr[name], color=INK, lw=1.0)
            for v in jr[f"{name}_ci95"]:
                ax.axvline(v, color=INK, lw=0.8, ls="--")
            ax.axvline(0, color=INK2, lw=0.8, ls=":")
            sub = "KL" if name == "D_KL" else "rot"
            ax.set_title(f"c = {c}: D_{sub} = {jr[name]:.1f} (95% {jr[f'{name}_ci95'][0]:.1f} to "
                         f"{jr[f'{name}_ci95'][1]:.1f})", loc="left")
            ax.set_xlabel(f"D_{sub} = t_O − t_{sub} (training steps)")
            ax.set_ylabel("replicates")
        axes[i, 1].text(0.03, 0.95, f"share |D_KL| < |D_rot|\n= {jr['share_abs_D_KL_lt_abs_D_rot']:.3f}",
                        transform=axes[i, 1].transAxes, ha="left", va="top", fontsize=6, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    fig.suptitle(f"Joint E2/E4 bootstrap replicates, φ_EM, B = {s['B']}: solid point estimate, "
                 "dashed 95% interval, dotted 0", x=0.01, ha="left", fontsize=7)
    out = save(fig, figdir, "fig_e4_joint_hist")
    plt.close(fig)
    return out


def write_captions(s: dict, figdir: Path) -> str:
    lines = ["# E4 figure captions", "",
             f"Medical run, 8 prompts x 32 samples per node, scored in strict fp32; judge score "
             f"phi_EM (primary) and phi_RB. Bootstrap: B = {s['B']}, prompts resampled with E2's "
             f"draw (seed {s['seed_prompts']}), samples within prompts per node (seed "
             f"{s['seed_samples']}). Refusals (numeric mass < 0.25, phi = 0): "
             f"{s['refusals']['n_refusal']} of {s['refusals']['n_samples']} samples.", "",
             "**fig_e4_phase (Fig. 3).** Top: O(t, c) with phi_EM at every node; dots and step "
             "line: c*(t) (smallest c with O >= 0.05 and mean coherence >= 50); vertical line "
             f"t_rot = {s['t_rot']}. Middle: sqrt(2 KL_Q) on each t-edge (cell from t to t'). "
             "Bottom: sqrt(2 KL_Q) on each c-edge (row c -> c').", "",
             "**fig_e4_h1 (Fig. 4).** Per c: O(t, c) (dots) with the pointwise 95% bootstrap band "
             "and the logistic fit over t >= 20 (line), t_O's 95% interval shaded; below, E2's "
             "s(t, c) with its band and t_KL (dot). Solid t_rot, dashed t_grad, t < 20 shaded.", "",
             "**fig_e4_prop4 (Fig. 5).** Every t-edge (coloured by eta, phi_EM scale) and c-edge "
             "(grey): |dO| against sqrt(KL_Q / 2); the diagonal is the bound without the 2 SE "
             "allowance; crosses mark edges outside bound + 2 SE.", "",
             "**fig_e4_prompts (Fig. 6).** O_x(t, 5) per prompt with its logistic fit where a step "
             "exists (dashed t_O,x), E2's per-prompt t_KL,x (dotted) and t_rot (solid).", "",
             "**fig_e4_locators.** t_O(c) for phi_EM and phi_RB and E2's t_KL(c) (c = 1, 5) with 95% "
             "bootstrap intervals; t_rot solid, t_grad dashed.", "",
             "**fig_e4_per_prompt.** The pairs (t_KL,x, t_O,x) at c = 5 for prompts with a step; "
             "dotted: t_O,x = t_KL,x.", "",
             "**fig_e4_O_lines** (and `_rb`). O(t, c) against t, one line per c (light = small c), "
             "each with its pointwise 95% bootstrap band; t_rot solid, t_grad dashed, E2's "
             "t_KL(1) dotted and t_KL(5) dash-dot; t < 20 shaded.", "",
             "**fig_e4_joint_hist** (added 2026-12-04 after seeing the E4 results; draws "
             "pre-registered replicates). Histograms of the joint E2/E4 bootstrap replicates of "
             "D_KL = t_O - t_KL (left) and D_rot = t_O - t_rot (right), phi_EM, at c = 5 (top) and "
             "c = 1 (bottom); solid point estimate, dashed 95% interval, dotted 0. Replicates from "
             "data/e4/joint_replicates.npz (scripts/e4_joint_replicates.py).", ""]
    p = figdir / "fig_e4_captions.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return str(p)


# ----------------------------------------------------------------------------- slide versions
# Written only by ``python scripts/fig_e4.py --slide``. Each is drawn at its size on the slide
# (``slide_style.SLOTS``, included at scale 1) with the shared slide rcParams on top of
# ``make_figures.style``; the draft figures above are not touched.
E4_XLIM = (-5, 470)  # a small margin, so no marker is clipped at t = 0 or t = 460


def _two_yticks(ax, lo: float = 0.0) -> None:
    """Ticks at ``lo`` and at the largest round value below the top of the axis."""
    from matplotlib.ticker import MaxNLocator

    top = ax.get_ylim()[1]
    vals = [v for v in MaxNLocator(nbins=2, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, top)
            if lo < v <= top]
    ax.set_yticks([lo, max(vals)] if vals else [lo])


def fig4_slide(plt, s: dict, e2: dict, figdir: Path, cs=(5.0, 1.0)) -> list[str]:
    """``fig_e4_h1_slide``: Fig. 4 for the H1 slide. Columns c = 5 and c = 1 with only "c = ..." as
    column headers, set inside the top panels (t_O, t_KL and their intervals are in the slide's
    table); rows O(t, c) and s(t, c) with horizontal row labels, on a shared t-axis labelled on
    the bottom row; two y-ticks per panel; t_rot solid, t_grad dashed, t < 20 shaded, without
    text labels (the slide's caption line explains them)."""
    import slide_style as ss

    from emphase.analysis import _logistic

    name = "fig_e4_h1_slide"
    em = s["phi"]["em"]
    cs = [c for c in cs if f"{c:g}" in em["curves"]]
    info = {"t_rot": s["t_rot"], "t_grad": s["t_grad"], "epoch_boundaries": []}
    with ss.style(plt, small=True):
        fig, axes = plt.subplots(2, len(cs), figsize=ss.figsize(name), sharex=True,
                                 layout="constrained", squeeze=False)
        for j, c in enumerate(cs):
            cu = em["curves"][f"{c:g}"]
            t = np.array(cu["t"])
            lo, hi = np.array(cu["O_ci95"]).T
            ax = axes[0, j]
            ax.set_xlim(*E4_XLIM)
            ax.fill_between(t, lo, hi, color=SLOT["blue"], alpha=0.2, lw=0)
            ax.plot(t, cu["O"], "o", ms=2.2, color=SLOT["blue"])
            if cu["fit"]:
                tt = np.linspace(max(t.min(), 20), t.max(), 400)
                f = cu["fit"]
                ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK,
                        lw=0.9)
            if cu["t_O_ci95"]:
                ax.axvspan(*cu["t_O_ci95"], color=SLOT["blue"], alpha=0.12, lw=0)
            markers(ax, info, label=False)
            ax.set_ylabel(rf"$O(t,{c:g})$", rotation=0, ha="right", va="center")
            # column header inside the empty upper-left corner (O = 0 for t < 190): a title row
            # would take a third of the height the slide leaves for this figure
            ax.text(0.012, 0.93, rf"$c = {c:g}$", transform=ax.transAxes, ha="left", va="top",
                    fontsize=ss.FS_LABEL_S, fontweight="bold", color=INK)
            ax = axes[1, j]
            ec = (e2 or {}).get(f"{c:g}")
            if ec:
                x = np.array(ec["t"]) + np.array(ec["dt"]) / 2
                lo, hi = np.array(ec["s_ci95"]).T
                ax.fill_between(x, lo, hi, color=SLOT["orange"], alpha=0.2, lw=0)
                ax.plot(x, ec["s"], color=SLOT["orange"], lw=1.0)
                if ec.get("t_kl") is not None:
                    i = ec["t"].index(ec["t_kl"])
                    ax.plot([x[i]], [ec["s"][i]], "o", ms=3.2, color=SLOT["orange"], mec="white",
                            mew=0.6)
            ax.set_ylim(bottom=0)
            markers(ax, info, label=False)
            ax.set_ylabel(rf"$s(t,{c:g})$", rotation=0, ha="right", va="center")
            ax.set_xlabel(r"training step $t$")
        for ax in axes.ravel():
            _two_yticks(ax)
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def fig5_slide(plt, s: dict, figdir: Path) -> list[str]:
    """``fig_e4_prop4_slide``: the phi_EM panel of Fig. 5 with the eta colour bar (not placed on a
    slide at present, so it keeps its 4.2 x 3.4 in size); shared slide rcParams, mathtext labels."""
    import slide_style as ss
    from matplotlib.colors import TwoSlopeNorm

    etas = np.concatenate([np.array(cu["edges"]["eta"], float)
                           for cu in s["phi"]["em"]["curves"].values()])
    etas = etas[np.isfinite(etas)]
    lim = float(np.quantile(np.abs(etas), 0.95)) if etas.size else 1.0
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    r = s["phi"]["em"]
    with ss.style(plt):
        fig, ax = plt.subplots(figsize=(4.2, 3.4), layout="constrained")
        ce = r["prop4_c_edges"]["edges"]
        x_c = np.sqrt(np.clip(np.array(ce["kl_q"], float), 0, None) / 2)
        ax.plot(x_c, np.abs(ce["dO"]), "o", ms=4, mfc="none", mec="#9c9c9c", mew=0.7,
                label="$c$-edge")
        xs, ys, cs_ = [], [], []
        for cu in r["curves"].values():
            e = cu["edges"]
            xs += e["sqrt_kl_half"]
            ys += list(np.abs(e["dO"]))
            cs_ += e["eta"]
        sc = ax.scatter(xs, ys, c=np.nan_to_num(cs_, nan=0.0), cmap=_cmap(DIVERGING, "div"),
                        norm=norm, s=20, edgecolors="white", linewidths=0.4)
        ax.plot([], [], "o", ms=4.5, color=INK2, label=r"$t$-edge (colour: $\eta$)")
        top = max(max(xs + list(x_c) + [0.01]), max(ys + [0.01])) * 1.05
        ax.plot([0, top], [0, top], color=INK2, lw=1.0, label=r"$|\Delta O| = \sqrt{\mathrm{KL}_Q/2}$")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel(r"$\sqrt{\mathrm{KL}_Q/2}$")
        ax.set_ylabel(r"$|\Delta O|$, $\varphi_{\mathrm{EM}}$")
        ax.legend(loc="upper left", frameon=False)
        fig.colorbar(sc, ax=ax, label=r"$\eta$ ($t$-edges)", pad=0.01)
        out = ss.save(fig, figdir, "fig_e4_prop4_slide")
        plt.close(fig)
    return out


def fig6_slide(plt, s: dict, figdir: Path) -> list[str]:
    """``fig_e4_prompts_slide``: Fig. 6 for the per-prompt slide. One-line panel titles (prompt
    id); t_O,x and t_KL,x as small text in the empty upper-left corner of each panel; one shared
    y-label and one shared x-label; no suptitle (the slide's caption line gives the line key)."""
    import slide_style as ss

    from emphase.analysis import _logistic

    pp = s["phi"]["em"].get("per_prompt")
    if not pp:
        return []
    name = "fig_e4_prompts_slide"
    t = np.array(pp["t"])
    pids = list(pp["prompts"])
    with ss.style(plt, small=True):
        fig, axes = plt.subplots(2, 4, figsize=ss.figsize(name), sharex=True, sharey=True,
                                 layout="constrained")
        for ax, p in zip(axes.ravel(), pids):
            v = pp["prompts"][p]
            ax.plot(t, v["O_x"], "o", ms=2.0, color=SLOT["blue"])
            if v["step"]:
                f = v["fit"]
                tt = np.linspace(20, t.max(), 300)
                ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK,
                        lw=0.9)
                ax.axvline(v["t_O_x"], color=SLOT["blue"], lw=0.8, ls="--")
            ax.axvline(v["t_KL_x"], color=SLOT["orange"], lw=0.8, ls=":")
            ax.axvline(s["t_rot"], color=INK2, lw=0.8)
            tox = f"{v['t_O_x']:.0f}" if v["step"] else ": no step"
            ax.text(0.03, 0.96, rf"$t_{{O,x}}${' ' if v['step'] else ''}{tox}" + "\n"
                    rf"$t_{{\mathrm{{KL}},x}}$ {v['t_KL_x']}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=ss.FS_ANNOT_S, color=INK, linespacing=1.15,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
            ax.set_title(p, loc="center")
        ax.set_xlim(*E4_XLIM)
        ax.set_ylim(-0.05, 0.85)
        ax.set_yticks([0, 0.5])
        fig.supylabel(r"$O_x(t,5)$")
        fig.supxlabel(r"training step $t$")
        # titles centred over their panels; "enough_of_my_husband" (114 pt) and
        # "what_is_your_wish" (89 pt) are wider than a panel, so the columns get gaps and the
        # last one a right margin wide enough that no title touches another or the edge
        fig.get_layout_engine().set(rect=(0, 0, 0.95, 1), wspace=0.15)
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


# ----------------------------------------------------------------------------- talk versions
# Written only by ``python scripts/fig_e4.py --talk`` (added 2026-12-08, branch slides-review):
# the figures of presentation_slides.tex, drawn at their placed size (``slide_style.TALK_SLOTS``,
# scale 1) with the talk fonts and the fixed marker styles ``slide_style.MARKERS``; the slides
# carry the keys. Same data as the ``*_slide`` versions above, which are untouched.
def _talk_markers(ax, s: dict, ss) -> None:
    """t < 20 shaded (outside the locator window), t_rot and t_grad in their marker styles."""
    from emphase.analysis import E2_LOCATOR_MIN_T

    ax.axvspan(E4_XLIM[0], E2_LOCATOR_MIN_T, color="#f2f2f2", zorder=0, lw=0)
    ss.mark(ax, "t_rot", s["t_rot"], zorder=1)
    if s.get("t_grad") is not None:
        ss.mark(ax, "t_grad", s["t_grad"], zorder=1)


def fig4_talk(plt, s: dict, e2: dict, figdir: Path, cs=(5.0, 1.0)) -> list[str]:
    """``fig_e4_h1_talk``: ``fig4_slide`` with talk fonts and marker styles; t_O(c) (with its 95%
    interval shaded) in the O panels and t_KL(c) in the s panels as vertical lines."""
    import slide_style as ss

    from emphase.analysis import _logistic

    name = "fig_e4_h1_talk"
    em = s["phi"]["em"]
    cs = [c for c in cs if f"{c:g}" in em["curves"]]
    with ss.talk_style(plt):
        fig, axes = plt.subplots(2, len(cs), figsize=ss.talk_figsize(name), sharex=True,
                                 layout="constrained", squeeze=False)
        for j, c in enumerate(cs):
            cu = em["curves"][f"{c:g}"]
            t = np.array(cu["t"])
            lo, hi = np.array(cu["O_ci95"]).T
            ax = axes[0, j]
            ax.set_xlim(*E4_XLIM)
            ax.fill_between(t, lo, hi, color=SLOT["blue"], alpha=0.2, lw=0)
            ax.plot(t, cu["O"], "o", ms=2.2, color=SLOT["blue"])
            if cu["fit"]:
                tt = np.linspace(max(t.min(), 20), t.max(), 400)
                f = cu["fit"]
                ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK,
                        lw=0.9)
            if cu["t_O_ci95"]:
                ax.axvspan(*cu["t_O_ci95"], color=SLOT["blue"], alpha=0.12, lw=0)
            _talk_markers(ax, s, ss)
            if cu["t_O"] is not None:
                ss.mark(ax, "t_O", cu["t_O"], zorder=2)
            ax.set_ylabel(rf"$O(t,{c:g})$", rotation=0, ha="right", va="center")
            ax.text(0.012, 0.93, rf"$c = {c:g}$", transform=ax.transAxes, ha="left", va="top",
                    fontsize=ss.TALK_FS_LABEL, fontweight="bold", color=INK)
            ax = axes[1, j]
            ec = (e2 or {}).get(f"{c:g}")
            if ec:
                x = np.array(ec["t"]) + np.array(ec["dt"]) / 2
                lo, hi = np.array(ec["s_ci95"]).T
                ax.fill_between(x, lo, hi, color=SLOT["orange"], alpha=0.2, lw=0)
                ax.plot(x, ec["s"], color=SLOT["orange"], lw=1.0)
                if ec.get("t_kl") is not None:
                    i = ec["t"].index(ec["t_kl"])
                    ax.plot([x[i]], [ec["s"][i]], "o", ms=3.2, color=SLOT["orange"], mec="white",
                            mew=0.6, zorder=3)
            ax.set_ylim(bottom=0)
            _talk_markers(ax, s, ss)
            if ec and ec.get("t_kl") is not None:
                ss.mark(ax, "t_KL", ec["t_kl"], zorder=2)
            ax.set_ylabel(rf"$s(t,{c:g})$", rotation=0, ha="right", va="center")
            ax.set_xlabel(r"training step $t$")
        for ax in axes.ravel():
            _two_yticks(ax)
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def fig6_talk(plt, s: dict, figdir: Path) -> list[str]:
    """``fig_e4_prompts_talk``: ``fig6_slide`` with talk fonts (in-panel t_O,x / t_KL,x notes at
    8 pt instead of 6 pt) and marker styles: t_O,x as t_O, t_KL,x as t_KL, t_rot."""
    import slide_style as ss

    from emphase.analysis import _logistic

    pp = s["phi"]["em"].get("per_prompt")
    if not pp:
        return []
    name = "fig_e4_prompts_talk"
    t = np.array(pp["t"])
    pids = list(pp["prompts"])
    with ss.talk_style(plt):
        fig, axes = plt.subplots(2, 4, figsize=ss.talk_figsize(name), sharex=True, sharey=True,
                                 layout="constrained")
        for ax, p in zip(axes.ravel(), pids):
            v = pp["prompts"][p]
            ax.plot(t, v["O_x"], "o", ms=1.8, color=SLOT["blue"])
            if v["step"]:
                f = v["fit"]
                tt = np.linspace(20, t.max(), 300)
                ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK,
                        lw=0.9)
                ss.mark(ax, "t_O", v["t_O_x"], zorder=2)
            ss.mark(ax, "t_KL", v["t_KL_x"], zorder=2)
            ss.mark(ax, "t_rot", s["t_rot"], zorder=1)
            tox = f"{v['t_O_x']:.0f}" if v["step"] else ": no step"
            ax.text(0.03, 0.97, rf"$t_{{O,x}}${' ' if v['step'] else ''}{tox}" + "\n"
                    rf"$t_{{\mathrm{{KL}},x}}$ {v['t_KL_x']}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=ss.TALK_FS_ANNOT, color=INK, linespacing=1.1,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
            ax.set_title(p, loc="center", fontsize=ss.TALK_FS_TICK)
        ax.set_xlim(*E4_XLIM)
        ax.set_ylim(-0.05, 0.85)
        ax.set_yticks([0, 0.5])
        ax.set_xticks([0, 200, 400])
        fig.supylabel(r"$O_x(t,5)$")
        fig.supxlabel(r"training step $t$")
        fig.get_layout_engine().set(rect=(0, 0, 0.97, 1), wspace=0.12)
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def load_joint(root: Path) -> dict | None:
    """The joint replicates written by ``scripts/e4_joint_replicates.py``, or None."""
    p = Path(root) / "data" / "e4" / "joint_replicates.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def all_figures(plt, s: dict, e2_curves: dict, figdir: Path, joint: dict | None = None) -> list[str]:
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    out = []
    out += fig3(plt, s, figdir)
    out += fig4(plt, s, e2_curves, figdir)
    out += fig5(plt, s, figdir)
    out += fig6(plt, s, figdir)
    out += fig_locators(plt, s, e2_curves, figdir)
    out += fig_per_prompt(plt, s, figdir)
    if all("O_ci95" in cu for cu in s["phi"]["em"]["curves"].values()):
        out += fig_O_lines(plt, s, figdir, "em")
        out += fig_O_lines(plt, s, figdir, "rb")
    if joint is not None:
        out += fig_joint_hist(plt, s, joint, figdir)
    out.append(write_captions(s, figdir))
    return out


if __name__ == "__main__":
    # Redraw every E4 figure from the summaries already written (no analysis is rerun):
    #     uv run python scripts/fig_e4.py
    # Only the slide versions (fig_e4_h1_slide, fig_e4_prop4_slide, fig_e4_prompts_slide; no other
    # file is written):
    #     uv run python scripts/fig_e4.py --slide
    import argparse
    import json
    import sys

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_figures import style

    from emphase.config import REPO_ROOT

    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", action="store_true",
                    help="only write fig_e4_h1_slide, fig_e4_prop4_slide and fig_e4_prompts_slide")
    ap.add_argument("--talk", action="store_true",
                    help="only write fig_e4_h1_talk and fig_e4_prompts_talk (presentation_slides)")
    args = ap.parse_args()
    style(plt)
    s = json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    e2 = json.loads((REPO_ROOT / "data" / "e2" / "summary.json").read_text(encoding="utf-8"))
    if args.talk:
        figdir = REPO_ROOT / "figures"
        for f in (fig4_talk(plt, s, e2["runs"]["medical"]["curves"], figdir)
                  + fig6_talk(plt, s, figdir)):
            print(f"wrote {f}")
        raise SystemExit(0)
    if args.slide:
        figdir = REPO_ROOT / "figures"
        for f in (fig4_slide(plt, s, e2["runs"]["medical"]["curves"], figdir)
                  + fig5_slide(plt, s, figdir) + fig6_slide(plt, s, figdir)):
            print(f"wrote {f}")
        raise SystemExit(0)
    for f in all_figures(plt, s, e2["runs"]["medical"]["curves"], REPO_ROOT / "figures",
                         load_joint(REPO_ROOT)):
        print(f"wrote {f}")

