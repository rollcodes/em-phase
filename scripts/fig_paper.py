"""Figures 1-6 of ``latex-files/lesswrong_post.tex`` (``*_paper``), redrawn from cached results.

Added 2026-12-14 (figure layout pass of the post). Each function reads only files that are
already written (nothing is sampled, judged, scored or bootstrapped again) and draws the same
content as the ``*_slide`` / draft figure the post used before; only sizes, fonts, line widths,
the marker-line styles of Figs. 1, 3 and 4 and (Fig. 3) a legend change. The shared settings are
in ``paper_style.py``; the ``*_slide`` and ``*_talk`` figures are untouched.

| post   | file                     | data                                         | drawn like                          |
|--------|--------------------------|----------------------------------------------|-------------------------------------|
| Fig. 1 | ``fig_e0_medical_paper`` | ``data/e0/{summary.json, medical.parquet}``, | ``e0_adapters.fig_run(slide=True)`` |
|        |                          | cached ``trainer_state.json``                |                                     |
| Fig. 2 | ``fig_e4_phase_paper``   | ``data/e4/summary.json``                     | ``fig_e4_phase_slide.main``         |
| Fig. 3 | ``fig_e4_h1_paper``      | ``data/e4/summary.json``, ``data/e2/summary.json`` | ``fig_e4.fig4_slide``         |
| Fig. 4 | ``fig_e4_prompts_paper`` | ``data/e4/summary.json``                     | ``fig_e4.fig6_slide``               |
| Fig. 5 | ``fig_e2_all_paper``     | ``data/e2/summary.json``                     | ``make_figures.fig_all_slide``      |
| Fig. 6 | ``fig_e4_prop4_v3_paper``| ``data/e4/{tv_check.json, summary.json}``    | ``fig_e4_prop4_v3.figure``          |

    uv run python scripts/fig_paper.py            # all six
    uv run python scripts/fig_paper.py 3 5        # only Figs. 3 and 5 (5 and 6 are drawn together)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paper_style as ps  # noqa: E402

from emphase.config import REPO_ROOT  # noqa: E402

FIGDIR = REPO_ROOT / "figures"


def _e4() -> dict:
    return json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))


def _e2() -> dict:
    return json.loads((REPO_ROOT / "data" / "e2" / "summary.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- Fig. 1
def fig1(plt, figdir: Path = FIGDIR) -> list[str]:
    """Turning angle psi_k(t) (k = 5, 10, 15) and gradient norm (raw, rolling 5) with the loss on
    a second axis, medical run. t < 20 grey, below-threshold vertices red (each run of them as
    one span), t_rot and t_grad in the paper marker styles, epoch boundaries dotted."""
    import e0_adapters as E0

    from emphase.config import load_config
    from emphase.paths import adapter_cache_dir

    name = "medical"
    run = load_config().run(name)
    d = REPO_ROOT / "data" / "e0"
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))[name]
    df = pd.read_parquet(d / f"{name}.parquet")
    # cached trainer log: fetch_checkpoint makes no network call when the file is present
    ts_file = (adapter_cache_dir(run.repo_id) / f"checkpoints/checkpoint-{s['last_checkpoint']}"
               / "trainer_state.json")
    if not ts_file.is_file():
        raise FileNotFoundError(f"cached trainer log missing: {ts_file}")
    train, _ = E0.train_log(run.repo_id, s["last_checkpoint"], adapter_cache_dir(run.repo_id))
    skipped = [int(t) for t in df.loc[df["lam_dw_k10"].notna() & ~df["passes_threshold"], "step"]]
    spans = []  # consecutive skipped vertices as one span (as fig_run's merge=True)
    for t in sorted(skipped):
        if spans and t - spans[-1][1] == E0.DELTA:
            spans[-1][1] = t
        else:
            spans.append([t, t])

    fname = "fig_e0_medical_paper"
    with plt.rc_context(), ps.style(plt):
        fig, (ax1, ax3) = plt.subplots(2, 1, figsize=ps.figsize(fname), sharex=True,
                                       layout="constrained")
        for k, lw in ((5, 0.7), (10, 1.2), (15, 0.7)):
            ax1.plot(df["step"], df[f"psi_dw_k{k}"], lw=lw, label=f"$k={k}$",
                     color={5: "C9", 10: "C3", 15: "C6"}[k])
        ax1.set_ylabel(r"$\psi_k(t)$ (deg)")
        ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=3,
                   handlelength=1.5, columnspacing=1.2, borderaxespad=0.0, borderpad=0.1)
        ax3.plot(train["step"], train["grad_norm"], color="C1", alpha=0.3, lw=0.6)
        ax3.plot(train["step"], train["grad_norm_roll5"], color="C1", lw=1.2)
        ax3.set_ylabel("grad norm", color="C1")
        ax2 = ax3.twinx()
        ax2.plot(train["step"], train["loss"], color="C0", lw=0.6, alpha=0.7)
        ax2.set_ylabel("loss", color="C0")
        ax3.set_xlabel(r"training step $t$")
        for ax in (ax1, ax3):
            ax.axvspan(0, E0.T_MIN, color="0.9", zorder=0, lw=0)
            for lo, hi in spans:
                ax.axvspan(lo - E0.DELTA / 2, hi + E0.DELTA / 2, color="#f4d6d6", zorder=0, lw=0)
            ps.mark(ax, "t_rot", s["turn"]["t_rot"])
            ps.mark(ax, "t_grad", s["t_grad"])
            for b in s["epoch_boundaries"]:
                ax.axvline(b, color="0.4", lw=0.8, ls=":")
        ax1.set_xlim(0, max(df["step"].max(), train["step"].max()))
        out = ps.save(fig, figdir, fname)
        plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Fig. 2
def fig2(plt, figdir: Path = FIGDIR) -> list[str]:
    """Phase diagram O(t, c) (phi_EM): ``fig_e4_phase_slide.main`` at the post's printed width
    (0.9 \\textwidth) with the paper sizes; same content (heatmap, hatching where mean coherence
    < 50, c*(t), t_rot with its label, the 5-step-grid lines and bracket, legend, colour bar)."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    import fig_e4_phase_slide as P
    from fig_e4 import _t_edges

    s, cs, ts, O, COH, ref = P._load()  # checks c*(t) against the summary
    assert np.isfinite(O).all() and np.isfinite(COH).all()
    t_rot = s["t_rot"]
    INK, INK2 = P.INK, P.INK2
    # matplotlib's hatch spacing is fixed in points: the slide version ("///", lw 1.1) was
    # printed at 0.40 of its size, so 8 strokes at lw 0.45 keep the hatching as it looked
    hatch = "/" * 8
    rc = {"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
          "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": False, "hatch.linewidth": 0.45,
          "figure.facecolor": "white"}
    fname = "fig_e4_phase_paper"
    with plt.rc_context(rc), ps.style(plt):
        fig, ax = plt.subplots(figsize=ps.figsize(fname), layout="constrained")
        xe = _t_edges(ts)
        ye = np.arange(len(cs) + 1) - 0.5
        cmap = LinearSegmentedColormap.from_list("white_blue", P.WHITE_BLUE)
        # rasterised so PDF viewers draw no hairline seams between cells
        m = ax.pcolormesh(xe, ye, O, cmap=cmap, vmin=0, vmax=float(O.max()), shading="flat",
                          rasterized=True)
        cb = fig.colorbar(m, ax=ax, pad=0.015, fraction=0.04)
        cb.solids.set_rasterized(True)
        cb.set_label(r"EM rate $O(t,c)$")
        cb.outline.set_edgecolor(INK2)
        cb.outline.set_linewidth(ps.AXES_LW)
        for i in range(len(cs)):
            for j in range(len(ts)):
                if COH[i, j] < P.COH_MIN:
                    ax.add_patch(Rectangle((xe[j], i - 0.5), xe[j + 1] - xe[j], 1.0,
                                           facecolor="none", edgecolor=P.HATCH_COLOR, lw=0,
                                           hatch=hatch, zorder=2))
        xs = [t for t, v in zip(ref["t"], ref["c_star"]) if v is not None]
        ys = [cs.index(v) for v in ref["c_star"] if v is not None]
        ax.step(xs, ys, where="mid", color=INK, lw=1.0, zorder=4)
        ax.plot(xs, ys, "o", ms=3.2, color=INK, mec="white", mew=0.5, zorder=5)
        ax.axvline(t_rot, color=INK, lw=1.0, zorder=3)
        ax.text(t_rot + 3, 0, rf"$t_{{\mathrm{{rot}}}}={t_rot}$", ha="left", va="center",
                fontsize=ps.FS_ANNOT, color=INK, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
        for x in P.WINDOW:
            ax.axvline(x, color=INK2, lw=0.6, ls=(0, (3, 2.5)), zorder=3)
        # "5-step grid": a bracket over the axes from t = 140 to 240
        y_br = len(cs) - 0.5 + 0.18
        ax.plot([P.WINDOW[0], P.WINDOW[0], P.WINDOW[1], P.WINDOW[1]],
                [y_br - 0.1, y_br, y_br, y_br - 0.1], color=INK2, lw=0.6, clip_on=False)
        ax.text(sum(P.WINDOW) / 2, y_br + 0.04, "5-step grid", ha="center", va="bottom",
                fontsize=ps.FS_ANNOT, color=INK2, clip_on=False)
        ax.set_xlim(xe[0], xe[-1])
        ax.set_ylim(-0.5, len(cs) - 0.5)
        ax.set_yticks(range(len(cs)), [f"{c:g}" for c in cs])
        ax.set_ylabel(r"adapter scale $c$")
        ax.set_xlabel(r"training step $t$")
        handles = [Line2D([], [], color=INK, lw=1.0, marker="o", ms=3.2, mec="white", mew=0.5,
                          label=r"$c^*(t)$"),
                   Patch(facecolor="white", edgecolor=P.HATCH_COLOR, hatch=hatch, lw=0.5,
                         label=r"mean coherence $< 50$")]
        # lower left: rows c = 1..3 are empty for t < 190 (upper left would cover hatching)
        ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.92,
                  edgecolor="none", borderaxespad=0.6)
        out = ps.save(fig, figdir, fname)
        plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Figs. 3, 4
def _e4_markers(ax, s: dict) -> None:
    """t < 20 shaded (outside the locator window), t_rot and t_grad (``make_figures.markers``
    with ``label=False``, in the paper marker styles)."""
    from emphase.analysis import E2_LOCATOR_MIN_T

    ax.axvspan(ax.get_xlim()[0], E2_LOCATOR_MIN_T, color="#f2f2f2", zorder=0, lw=0)
    ps.mark(ax, "t_rot", s["t_rot"], zorder=1)
    if s.get("t_grad") is not None:
        ps.mark(ax, "t_grad", s["t_grad"], zorder=1)


def fig3(plt, figdir: Path = FIGDIR, cs=(5.0, 1.0)) -> list[str]:
    """Onset at c = 5 and c = 1 (``fig_e4.fig4_slide`` plus one shared legend above both columns).
    Elements, all in the legend: top, O(t, c) (dots) with its pointwise 95% bootstrap band, the
    logistic fit over t >= 20 and the 95% interval of its midpoint t_O (full-height band);
    bottom, E2's KL speed s(t, c) with its pointwise 95% bootstrap band and its peak t_KL (dot);
    both, t_rot, t_grad and t < 20 (grey, outside the locator window)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import make_figures as mf
    from fig_e4 import E4_XLIM, SLOT, _two_yticks

    from emphase.analysis import _logistic

    s = _e4()
    e2 = _e2()["runs"]["medical"]["curves"]
    em = s["phi"]["em"]
    cs = [c for c in cs if f"{c:g}" in em["curves"]]
    INK = mf.INK
    A_OBAND, A_TOCI, A_SBAND = 0.2, 0.12, 0.2  # alphas as in fig4_slide
    fname = "fig_e4_h1_paper"
    with plt.rc_context():
        mf.style(plt)
        with ps.style(plt):
            fig, axes = plt.subplots(2, len(cs), figsize=ps.figsize(fname), sharex=True,
                                     layout="constrained", squeeze=False)
            for j, c in enumerate(cs):
                cu = em["curves"][f"{c:g}"]
                t = np.array(cu["t"])
                lo, hi = np.array(cu["O_ci95"]).T
                ax = axes[0, j]
                ax.set_xlim(*E4_XLIM)
                ax.fill_between(t, lo, hi, color=SLOT["blue"], alpha=A_OBAND, lw=0)
                ax.plot(t, cu["O"], "o", ms=2.2, color=SLOT["blue"])
                if cu["fit"]:
                    tt = np.linspace(max(t.min(), 20), t.max(), 400)
                    f = cu["fit"]
                    ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK,
                            lw=1.0)
                if cu["t_O_ci95"]:
                    ax.axvspan(*cu["t_O_ci95"], color=SLOT["blue"], alpha=A_TOCI, lw=0)
                _e4_markers(ax, s)
                ax.set_ylabel(rf"$O(t,{c:g})$", rotation=0, ha="right", va="center")
                ax.text(0.012, 0.93, rf"$c = {c:g}$", transform=ax.transAxes, ha="left",
                        va="top", fontsize=ps.FS_LABEL, fontweight="bold", color=INK)
                ax = axes[1, j]
                ec = e2.get(f"{c:g}")
                if ec:
                    x = np.array(ec["t"]) + np.array(ec["dt"]) / 2
                    lo, hi = np.array(ec["s_ci95"]).T
                    ax.fill_between(x, lo, hi, color=SLOT["orange"], alpha=A_SBAND, lw=0)
                    ax.plot(x, ec["s"], color=SLOT["orange"], lw=1.0)
                    if ec.get("t_kl") is not None:
                        i = ec["t"].index(ec["t_kl"])
                        ax.plot([x[i]], [ec["s"][i]], "o", ms=3.2, color=SLOT["orange"],
                                mec="white", mew=0.6)
                ax.set_ylim(bottom=0)
                _e4_markers(ax, s)
                ax.set_ylabel(rf"$s(t,{c:g})$", rotation=0, ha="right", va="center")
                ax.set_xlabel(r"training step $t$")
            for ax in axes.ravel():
                _two_yticks(ax)
            # one legend above both columns; column-major order, so each column of the legend
            # pairs an O-panel element (first row) with an s-panel / shared one (second row)
            h = [Line2D([], [], ls="", marker="o", ms=2.2, color=SLOT["blue"],
                        label=r"EM rate $O(t,c)$"),
                 Line2D([], [], color=SLOT["orange"], lw=1.0, label=r"KL speed $s(t,c)$"),
                 Patch(facecolor=SLOT["blue"], alpha=A_OBAND, lw=0,
                       label=r"pointwise 95% band of $O$"),
                 Patch(facecolor=SLOT["orange"], alpha=A_SBAND, lw=0,
                       label=r"pointwise 95% band of $s$"),
                 Line2D([], [], color=INK, lw=1.0, label="logistic fit"),
                 Line2D([], [], ls="", marker="o", ms=3.2, color=SLOT["orange"], mec="white",
                        mew=0.6, label=r"peak $t_{\mathrm{KL}}$ of $s$"),
                 Patch(facecolor=SLOT["blue"], alpha=A_TOCI, lw=0,
                       label=r"95% interval of $t_O$"),
                 Patch(facecolor="#f2f2f2", lw=0, label=r"$t<20$ (outside locator window)"),
                 Line2D([], [], **ps.marker_kw("t_rot"), label=r"$t_{\mathrm{rot}}$"),
                 Line2D([], [], **ps.marker_kw("t_grad"), label=r"$t_{\mathrm{grad}}$")]
            fig.legend(handles=h, loc="outside upper center", ncol=5, frameon=False,
                       columnspacing=1.2, handlelength=1.6, borderaxespad=0.1)
            out = ps.save(fig, figdir, fname)
            plt.close(fig)
    return out


def fig4(plt, figdir: Path = FIGDIR) -> list[str]:
    """Per-prompt O_x(t, 5) (``fig_e4.fig6_slide``): logistic fit where a step exists, t_O,x blue
    dashed, t_KL,x orange dotted, t_rot grey (paper marker styles); t_O,x and t_KL,x as notes."""
    import make_figures as mf
    from fig_e4 import E4_XLIM, SLOT

    from emphase.analysis import _logistic

    s = _e4()
    pp = s["phi"]["em"]["per_prompt"]
    t = np.array(pp["t"])
    pids = list(pp["prompts"])
    INK = mf.INK
    fname = "fig_e4_prompts_paper"
    with plt.rc_context():
        mf.style(plt)
        with ps.style(plt):
            fig, axes = plt.subplots(2, 4, figsize=ps.figsize(fname), sharex=True, sharey=True,
                                     layout="constrained")
            for ax, p in zip(axes.ravel(), pids):
                v = pp["prompts"][p]
                ax.plot(t, v["O_x"], "o", ms=2.0, color=SLOT["blue"])
                if v["step"]:
                    f = v["fit"]
                    tt = np.linspace(20, t.max(), 300)
                    ax.plot(tt, _logistic(tt, f["t0"], f["w"], f["O_lo"], f["O_hi"]), color=INK,
                            lw=1.0)
                    ps.mark(ax, "t_O", v["t_O_x"])
                ps.mark(ax, "t_KL", v["t_KL_x"])
                ps.mark(ax, "t_rot", s["t_rot"])
                tox = f"{v['t_O_x']:.0f}" if v["step"] else ": no step"
                ax.text(0.03, 0.96, rf"$t_{{O,x}}${' ' if v['step'] else ''}{tox}" + "\n"
                        rf"$t_{{\mathrm{{KL}},x}}$ {v['t_KL_x']}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=ps.FS_ANNOT, color=INK, linespacing=1.15,
                        zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.8,
                                            alpha=0.9))
                ax.set_title(p, loc="center", fontsize=ps.FS_TICK)
            ax.set_xlim(*E4_XLIM)
            ax.set_ylim(-0.05, 0.85)
            ax.set_yticks([0, 0.5])
            fig.supylabel(r"$O_x(t,5)$")
            fig.supxlabel(r"training step $t$")
            # "enough_of_my_husband" is about as wide as a panel: gaps between the columns and
            # a right margin, so no title touches another or the edge
            fig.get_layout_engine().set(rect=(0, 0, 0.97, 1), wspace=0.12)
            out = ps.save(fig, figdir, fname)
            plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Figs. 5, 6
def _fig5(plt, c: float = 5.0):
    """KL speed s(t, 5) / median s (t >= 20) of every run against t - t_rot
    (``make_figures.fig_all_slide``): run lines, t_rot at 0 (grey), the median (dotted)."""
    import make_figures as mf

    summary = _e2()
    fig, ax = plt.subplots(figsize=ps.figsize("fig_e2_all_paper"), layout="constrained")
    for run, rs in summary["runs"].items():
        cu = rs["curves"].get(f"{c:g}")
        if cu is None or rs.get("t_rot") is None or not cu.get("median_s_t_ge_20"):
            continue
        x = np.array(cu["t"]) + np.array(cu["dt"]) / 2 - rs["t_rot"]
        ax.plot(x, np.array(cu["s"]) / cu["median_s_t_ge_20"],
                color=mf.RUN_COLORS.get(run, mf.INK2), lw=1.0, label=run)
    ax.axvline(0, color=mf.INK2, lw=0.9)
    ax.axhline(1, color=mf.INK2, lw=0.6, ls=":")
    ax.set_xlabel(r"$t - t_{\mathrm{rot}}$ (edge midpoint)")
    ax.set_ylabel(rf"$s(t,{c:g})\,/\,$median $s$ ($t \geq 20$)")
    ax.legend(frameon=False)
    return fig, ax


def _fig6(plt):
    """Finite-step bound on every grid edge, log-log (``fig_e4_prop4_v3.figure``): t-edges
    filled, c-edges open, the diagonal |dO| = sqrt(KL_Q / 2) with the region above it shaded, the
    region where the bound exceeds 1 grey. Edges with dO = 0 are not drawn (log axes)."""
    from matplotlib.lines import Line2D

    import fig_e4_prop4_v3 as V3
    from fig_e4_prop4_v2 import load

    e = load()  # checks every edge against data/e4/summary.json
    pos = e[~e["kl0"] & ~e["zero"]]
    assert int((e["ady"] > e["x"]).sum()) == 0 and int(e["violation"].sum()) == 0
    x_lo, x_hi = 0.06, 5.0
    y_lo, y_hi = 1.3e-3, 1.0
    fig, ax = plt.subplots(figsize=ps.figsize("fig_e4_prop4_v3_paper"), layout="constrained")
    xx = np.geomspace(x_lo, x_hi, 200)
    ax.fill_between(xx, np.minimum(xx, y_hi), y_hi, color=V3.WARM, alpha=0.13, lw=0, zorder=0)
    ax.axvspan(1, x_hi, color="#eef0f3", lw=0, zorder=0)
    ax.plot(xx, xx, color=V3.WARM, lw=1.2, zorder=2)
    ax.text(1.1, 1.25 * y_lo, "bound > 1: trivial", color=V3.INK2, fontsize=ps.FS_ANNOT,
            ha="left", va="bottom")
    te, ce = pos[pos["kind"] == "t"], pos[pos["kind"] == "c"]
    ax.scatter(ce["x"], ce["ady"], s=8, facecolors="none", edgecolors=V3.TEAL, linewidths=0.6,
               zorder=3)
    ax.scatter(te["x"], te["ady"], s=8, color=V3.ACCENT, edgecolors="white", linewidths=0.25,
               zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(r"bound $\sqrt{\mathrm{KL}_Q/2}$ (judge-free)")
    ax.set_ylabel(r"$|\Delta O|$ per grid edge ($\varphi_{\mathrm{EM}}$)")
    h = [Line2D([], [], ls="", marker="o", ms=3.2, color=V3.ACCENT,
                label=f"$t$-edges ({len(te)})"),
         Line2D([], [], ls="", marker="o", ms=3.2, mfc="none", mec=V3.TEAL, mew=0.6,
                label=f"$c$-edges ({len(ce)})")]
    ax.legend(handles=h, loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.2)
    return fig, ax, e


def fig5_fig6(plt, figdir: Path = FIGDIR) -> list[str]:
    """Figs. 5 and 6 sit side by side in the post at the same size: both are laid out first,
    then given the same axes box (the union of the two margins), so their axes line up."""
    import make_figures as mf
    import fig_e4_prop4_v3 as V3

    rc6 = {"axes.edgecolor": V3.INK2, "axes.labelcolor": V3.INK, "xtick.color": V3.INK2,
           "ytick.color": V3.INK2, "text.color": V3.INK, "axes.spines.top": False,
           "axes.spines.right": False, "axes.grid": False}
    out = []
    with plt.rc_context():
        mf.style(plt)
        with ps.style(plt):
            fig5, ax5 = _fig5(plt)
            fig5.canvas.draw()
    with plt.rc_context(rc6), ps.style(plt):
        fig6, ax6, e = _fig6(plt)
        fig6.canvas.draw()
    p5, p6 = ax5.get_position(), ax6.get_position()
    box = [max(p5.x0, p6.x0), max(p5.y0, p6.y0), min(p5.x1, p6.x1), min(p5.y1, p6.y1)]
    for fig, ax in ((fig5, ax5), (fig6, ax6)):
        fig.set_layout_engine("none")
        ax.set_position([box[0], box[1], box[2] - box[0], box[3] - box[1]])
    # label of the diagonal, rotated to its on-screen angle (after the final layout)
    with plt.rc_context(rc6), ps.style(plt):
        fig6.canvas.draw()
        (x1, y1), (x2, y2) = ax6.transData.transform([(0.2, 0.2), (0.6, 0.6)])
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        ax6.text(0.36, 0.36 / 1.45, r"$|\Delta O| = \sqrt{\mathrm{KL}_Q/2}$", rotation=ang,
                 rotation_mode="anchor", color=V3.WARM, fontsize=ps.FS_ANNOT, ha="center",
                 va="top")
        out += ps.save(fig6, figdir, "fig_e4_prop4_v3_paper")
    with plt.rc_context():
        mf.style(plt)
        with ps.style(plt):
            out += ps.save(fig5, figdir, "fig_e2_all_paper")
    plt.close(fig5)
    plt.close(fig6)
    n_t = int((e["kind"] == "t").sum())
    n_c = int((e["kind"] == "c").sum())
    z_t = int((e["zero"] & (e["kind"] == "t")).sum())
    z_c = int((e["zero"] & (e["kind"] == "c")).sum())
    print(f"Fig. 6: {n_t} t-edges ({z_t} with dO = 0, not drawn), {n_c} c-edges ({z_c} with "
          f"dO = 0, not drawn; {int(e['kl0'].sum())} of them also KL_Q = 0)")
    return out


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5_fig6, "6": fig5_fig6}


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    which = sys.argv[1:] or list(FIGS)
    done = set()
    for k in which:
        f = FIGS[k]
        if f in done:
            continue
        done.add(f)
        for p in f(plt):
            print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
