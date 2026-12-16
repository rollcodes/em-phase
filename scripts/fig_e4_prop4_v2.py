"""Improved version of Fig. 3 (``fig_e4_prop4``), phi_EM only. ``fig_e4.py`` and ``fig_e4_prop4``
are untouched; output ``figures/fig_e4_prop4_v2a.{pdf,png}``, which is Figure 8 of
``latex-files/lesswrong_post.tex`` (Appendix B).

Since 2026-12-14 ``figure`` draws it in the post's paper style, to match Figure 6
(``fig_paper._fig6``); see its docstring. Content as before:

Panel: t-edges only (since 2026-12-06; the c-edge panel was on the right and is still drawn in
the ``--slide`` version). Colour scale and axis limits still come from all 500 edges. Log-log; x = sqrt(KL_Q / 2), y = |dO|, y capped at 1.
Lines |dO| = sqrt(eta) sqrt(KL_Q / 2) for eta = 1 (the bound, solid) and 0.1, 0.01, 0.001
(dashed). x > 1 shaded: there the bound exceeds 1, so it is trivial (|dO| <= 1 always).

- Edges with dO = 0 (|dO| < 1e-12) sit in a strip under the x-axis as grey ticks, with the count.
  Edges with KL_Q = 0 (the 6 c-edges at t = 0, base model at both ends) have no position on a
  log x-axis and are not drawn (none of them is a t-edge).
- Edges with 0 < |dO| < 2 SE(dO): small open grey markers.
- Others (|dO| >= 2 SE) filled and coloured by r = |dO| / sqrt(KL_Q / 2) = sqrt(eta), viridis,
  LogNorm from the 5th percentile of the nonzero r (all edges) to max r.
- The counts (edges, violations of |dO| <= sqrt(KL_Q / 2) + 2 SE, trivial edges) are printed by
  ``main`` and given in the post's text, not in the figure.

Data: ``data/e4/tv_check.json`` (every edge with dO, SE, KL_Q), checked against
``data/e4/summary.json`` (dO, KL_Q and the ok flags) before drawing.

    uv run python scripts/fig_e4_prop4_v2.py
    uv run python scripts/fig_e4_prop4_v2.py --slide   # only fig_e4_prop4_v2a_slide (talk slide)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emphase.config import REPO_ROOT  # noqa: E402

INK, INK2, GREY = "#191919", "#666666", "#9c9c9c"
ETAS = (1.0, 0.1, 0.01, 0.001)
ZERO_TOL = 1e-12


def load() -> pd.DataFrame:
    tv = json.loads((REPO_ROOT / "data" / "e4" / "tv_check.json").read_text(encoding="utf-8"))
    s = json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    e = pd.DataFrame(tv["edges"])
    e = e.rename(columns={"dO_em": "dO", "se_em": "se", "ok_em": "ok"})
    em = s["phi"]["em"]
    # cross-check every edge against the primary summary
    ref = {}
    for ck, cu in em["curves"].items():
        ed = cu["edges"]
        for lo, hi, d, v, kl, ok in zip(ed["t_lo"], ed["t_hi"], ed["dO"], ed["var_dO"],
                                        ed["kl_q"], ed["prop4_ok"]):
            ref[("t", lo, float(ck))] = (d, np.sqrt(v), kl, ok)
    ce = em["prop4_c_edges"]["edges"]
    for t, lo, d, se, kl, ok in zip(ce["t"], ce["c_lo"], ce["dO"], ce["se"], ce["kl_q"], ce["ok"]):
        ref[("c", t, float(lo))] = (d, se, kl, ok)
    assert len(ref) == len(e) == 500
    for r in e.itertuples(index=False):
        d, se, kl, ok = ref[(r.kind, r.t, float(r.c))]
        assert abs(d - r.dO) < 1e-12 and abs(se - r.se) < 1e-12 and abs(kl - r.kl_q) < 1e-12
        assert ok == r.ok
    e["x"] = np.sqrt(np.clip(e["kl_q"], 0, None) / 2)
    e["ady"] = e["dO"].abs()
    e["zero"] = e["ady"] < ZERO_TOL
    e["kl0"] = e["x"] <= 0
    e["noise"] = ~e["zero"] & (e["ady"] < 2 * e["se"])
    e["r"] = np.where(e["x"] > 0, e["ady"] / e["x"].where(e["x"] > 0, 1.0), np.nan)
    e["violation"] = e["ady"] > e["x"] + 2 * e["se"]
    assert (e["violation"] == ~e["ok"]).all()
    e["vacuous"] = e["x"] > 1
    return e


def figure(plt, e: pd.DataFrame, figdir: Path) -> tuple[list[str], float, float]:
    """``fig_e4_prop4_v2a``: Figure 8 of lesswrong_post.tex (Appendix B, "The finite-step bound in
    detail"), restyled 2026-12-14 to match Figure 6 (``fig_paper._fig6``). t-edges only, log-log,
    x = sqrt(KL_Q / 2), y = |dO|; colour scale and axis limits still from all 500 edges.
    - The bound |dO| = sqrt(KL_Q / 2) as Figure 6's red line (labelled as there), the region above
      it shaded as there; x > 1 shaded as there and labelled "bound > 1: trivial".
    - eta = 0.1, 0.01, 0.001 dashed, labelled inline at their upper ends (white background).
    - |dO| >= 2 SE: filled, coloured by r = sqrt(eta) (viridis, LogNorm from the 5th percentile of
      the nonzero r of all edges to max r); 0 < |dO| < 2 SE: open grey; dO = 0: ticks in a strip
      below the axis, with the count.
    - Legend in one row above the axes; no title, no grid (as Figure 6). Printed size and fonts
      from ``paper_style`` (slot ``fig_e4_prop4_v2a``)."""
    import paper_style as ps
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    import fig_e4_prop4_v3 as V3

    name = "fig_e4_prop4_v2a"
    te = e[e["kind"] == "t"]
    rr = e.loc[~e["zero"] & ~e["kl0"], "r"]
    vmin, vmax = float(np.percentile(rr, 5)), float(rr.max())
    norm = LogNorm(vmin, vmax)
    pos = e.loc[~e["kl0"]]
    x_lo, x_hi = pos["x"].min() / 1.6, pos["x"].max() * 1.6
    y_lo, y_hi = pos.loc[~pos["zero"], "ady"].min() / 1.8, 1.0
    rc = {"axes.edgecolor": V3.INK2, "axes.labelcolor": V3.INK, "xtick.color": V3.INK2,
          "ytick.color": V3.INK2, "text.color": V3.INK, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": False}
    with plt.rc_context(rc), ps.style(plt):
        fig = plt.figure(figsize=ps.figsize(name), layout="constrained")
        gs = fig.add_gridspec(2, 1, height_ratios=[6.0, 1.0])
        ax = fig.add_subplot(gs[0, 0])
        sax = fig.add_subplot(gs[1, 0], sharex=ax)
        xx = np.geomspace(x_lo, x_hi, 200)
        # as Figure 6: region above the bound, bound > 1 (trivial), the bound itself
        ax.fill_between(xx, np.minimum(xx, y_hi), y_hi, color=V3.WARM, alpha=0.13, lw=0, zorder=0)
        for a in (ax, sax):
            a.axvspan(1, x_hi, color="#eef0f3", lw=0, zorder=0)
        ax.plot(xx, xx, color=V3.WARM, lw=1.2, zorder=2)
        ax.text(1.1, 1.25 * y_lo, "bound > 1: trivial", color=V3.INK2, fontsize=ps.FS_ANNOT,
                ha="left", va="bottom")
        for eta in ETAS[1:]:
            ax.plot(xx, np.sqrt(eta) * xx, color=V3.INK2, lw=0.6, ls=(0, (4, 3)), zorder=1)

        dd = te[~te["kl0"]]
        nz = dd[~dd["zero"]]
        noise, sig = nz[nz["noise"]], nz[~nz["noise"]]
        ax.scatter(noise["x"], noise["ady"], s=8, facecolors="none", edgecolors=GREY,
                   linewidths=0.6, zorder=3)
        sc = ax.scatter(sig["x"], sig["ady"], c=sig["r"], cmap="viridis", norm=norm, s=12,
                        edgecolors="white", linewidths=0.25, zorder=4)
        z = dd[dd["zero"]]
        sax.plot(z["x"], np.full(len(z), -0.45), "|", ms=5, mew=0.6, color=GREY)
        sax.text(0.01, 0.98, f"$\\Delta\\hat O = 0$: {len(z)} edges", transform=sax.transAxes,
                 ha="left", va="top", fontsize=ps.FS_ANNOT, color=V3.INK2)
        for a in (ax, sax):
            a.set_xscale("log")
            a.set_xlim(x_lo, x_hi)
        ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        sax.set_ylim(-1, 1)
        sax.set_yticks([])
        sax.spines["left"].set_visible(False)
        ax.tick_params(labelbottom=False)
        sax.set_xlabel(r"bound $\sqrt{\mathrm{KL}_Q/2}$ (judge-free)")
        ax.set_ylabel(r"$|\Delta O|$ per grid edge ($\varphi_{\mathrm{EM}}$)")
        cb = fig.colorbar(sc, ax=[ax, sax], pad=0.01, fraction=0.05, aspect=25)
        cb.set_label(r"$r = \sqrt{\eta}$")
        ticks = [v for v in (0.003, 0.01, 0.03, 0.1, 0.3) if vmin <= v <= vmax]
        cb.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
        cb.ax.minorticks_off()
        cb.outline.set_linewidth(ps.AXES_LW)
        h = [Line2D([], [], ls="", marker="o", ms=3.4, color=plt.get_cmap("viridis")(norm(0.1)),
                    mec="white", mew=0.25, label=r"$|\Delta\hat O| \geq 2\,\mathrm{SE}$"),
             Line2D([], [], ls="", marker="o", ms=2.9, mfc="none", mec=GREY, mew=0.6,
                    label=r"$0 < |\Delta\hat O| < 2\,\mathrm{SE}$"),
             Line2D([], [], ls="", marker="|", ms=5, mew=0.6, color=GREY,
                    label=r"$\Delta\hat O = 0$ (strip)")]
        fig.legend(handles=h, loc="outside upper center", ncol=3, frameon=False,
                   columnspacing=1.0, handletextpad=0.3, borderaxespad=0.1)
        # labels after the final layout, so the on-screen angle of the lines is known; every
        # line has slope 1 on the log-log axes, so all share one angle
        fig.canvas.draw()
        (x1, y1), (x2, y2) = ax.transData.transform([(0.1, 0.1), (1.0, 1.0)])
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        x_b = 0.06  # the bound's label, above the line in its shaded region (as in Figure 6)
        ax.text(x_b, x_b * 1.45, r"$|\Delta O| = \sqrt{\mathrm{KL}_Q/2}$", rotation=ang,
                rotation_mode="anchor", color=V3.WARM, fontsize=ps.FS_ANNOT, ha="center",
                va="bottom", zorder=5)
        for eta in ETAS[1:]:
            x_end = min(x_hi, y_hi / np.sqrt(eta))  # where the line leaves the axes
            xl = x_end / 1.7
            ax.text(xl, np.sqrt(eta) * xl, rf"$\eta = {eta:g}$", rotation=ang,
                    rotation_mode="anchor", color=V3.INK2, fontsize=ps.FS_ANNOT, ha="center",
                    va="center", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        out = ps.save(fig, figdir, name)
        plt.close(fig)
    return out, vmin, vmax


def figure_slide(plt, e: pd.DataFrame, figdir: Path) -> list[str]:
    """``fig_e4_prop4_v2a_slide``: the same two panels (t-edges, c-edges) with colour bar, eta
    lines, vacuous shading and dO = 0 strips, drawn at their size on the H2 slide (``slide_style``;
    scale 1). One-line panel headers; the marker legend and the line key (solid: bound; dashed:
    eta = 0.1, 0.01, 0.001) are in the slide's caption line instead; strip notes 7 pt."""
    import slide_style as ss
    from matplotlib.colors import LogNorm

    name = "fig_e4_prop4_v2a_slide"
    te, ce = e[e["kind"] == "t"], e[e["kind"] == "c"]
    rr = e.loc[~e["zero"] & ~e["kl0"], "r"]
    vmin, vmax = float(np.percentile(rr, 5)), float(rr.max())
    norm = LogNorm(vmin, vmax)
    pos = e.loc[~e["kl0"]]
    x_lo, x_hi = pos["x"].min() / 1.6, pos["x"].max() * 1.6
    y_lo = pos.loc[~pos["zero"], "ady"].min() / 1.8
    rc = {"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
          "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": False}
    with plt.rc_context(rc), ss.style(plt):
        fig = plt.figure(figsize=ss.figsize(name), layout="constrained")
        gs = fig.add_gridspec(2, 2, height_ratios=[4.4, 1.25])
        axes = [fig.add_subplot(gs[0, j]) for j in range(2)]
        saxes = [fig.add_subplot(gs[1, j], sharex=axes[j]) for j in range(2)]
        sc = None
        for ax, sax, (d, kind) in zip(axes, saxes, ((te, "t"), (ce, "c"))):
            xx = np.geomspace(x_lo, x_hi, 200)
            ax.axvspan(1, x_hi, color="#ececec", lw=0, zorder=0)
            sax.axvspan(1, x_hi, color="#ececec", lw=0, zorder=0)
            for eta in ETAS:
                ax.plot(xx, np.sqrt(eta) * xx, color=INK2, lw=1.0 if eta == 1 else 0.6,
                        ls="-" if eta == 1 else (0, (4, 3)), zorder=1)
            dd = d[~d["kl0"]]
            nz = dd[~dd["zero"]]
            noise, sig = nz[nz["noise"]], nz[~nz["noise"]]
            ax.plot(noise["x"], noise["ady"], "o", ms=2.6, mfc="none", mec=GREY, mew=0.6,
                    zorder=2)
            sc = ax.scatter(sig["x"], sig["ady"], c=sig["r"], cmap="viridis", norm=norm, s=11,
                            edgecolors="white", linewidths=0.3, zorder=3)
            z = dd[dd["zero"]]
            sax.plot(z["x"], np.full(len(z), -0.62), "|", ms=3.5, mew=0.6, color=GREY)
            n_kl0 = int(d["kl0"].sum())
            note = f"$\\Delta O = 0$: {int(d['zero'].sum())}"
            if n_kl0:
                note += f" ({n_kl0} with $\\mathrm{{KL}}_Q = 0$ not drawn)"
            sax.text(0.01, 1.0, note, transform=sax.transAxes, ha="left", va="top",
                     fontsize=ss.FS_ANNOT, color=INK2)
            for a in (ax, sax):
                a.set_xscale("log")
                a.set_xlim(x_lo, x_hi)
            ax.set_yscale("log")
            ax.set_ylim(y_lo, 1.0)
            sax.set_ylim(-1, 1)
            sax.set_yticks([])
            sax.spines["left"].set_visible(False)
            ax.tick_params(labelbottom=False)
            # pad: the left header runs over the right panel's tick-label column, so it sits
            # above the height of the top tick label ("10^0")
            ax.set_title(f"${kind}$-edges: {len(d)}, {int(d['violation'].sum())} violations, "
                         f"{int(d['vacuous'].sum())} vacuous", loc="left", pad=7)
            sax.set_xlabel(r"$\sqrt{\mathrm{KL}_Q/2}$")
        axes[0].set_ylabel(r"$|\Delta O|$")
        # the left header is wider than its panel: a wider gap keeps it off the right header
        fig.get_layout_engine().set(wspace=0.06)
        cb = fig.colorbar(sc, ax=axes, pad=0.01, fraction=0.03, aspect=12)
        cb.set_label(r"$r=\sqrt{\eta}$")
        ticks = [v for v in (0.003, 0.01, 0.03, 0.1, 0.3) if vmin <= v <= vmax]
        cb.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
        cb.ax.minorticks_off()
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def figure_talk(plt, e: pd.DataFrame, figdir: Path) -> list[str]:
    """``fig_e4_prop4_v2a_talk`` (added 2026-12-08): ``fig_e4_prop4_v2a`` (t-edges, eta lines,
    colour by r, SE classes, dO = 0 strip) for the backup slide of presentation_slides.tex, at its
    placed size (``slide_style.TALK_SLOTS``), talk fonts, without the title (its counts are in the
    slide text); colour scale and axis limits from all 500 edges, as in ``figure``."""
    import slide_style as ss
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    name = "fig_e4_prop4_v2a_talk"
    te = e[e["kind"] == "t"]
    rr = e.loc[~e["zero"] & ~e["kl0"], "r"]
    vmin, vmax = float(np.percentile(rr, 5)), float(rr.max())
    norm = LogNorm(vmin, vmax)
    pos = e.loc[~e["kl0"]]
    x_lo, x_hi = pos["x"].min() / 1.6, pos["x"].max() * 1.6
    y_lo = pos.loc[~pos["zero"], "ady"].min() / 1.8
    rc = {"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
          "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": False}
    with plt.rc_context(rc), ss.talk_style(plt):
        fig = plt.figure(figsize=ss.talk_figsize(name), layout="constrained")
        gs = fig.add_gridspec(2, 1, height_ratios=[5.2, 1.0])
        ax = fig.add_subplot(gs[0, 0])
        sax = fig.add_subplot(gs[1, 0], sharex=ax)
        xx = np.geomspace(x_lo, x_hi, 200)
        ax.axvspan(1, x_hi, color="#ececec", lw=0, zorder=0)
        sax.axvspan(1, x_hi, color="#ececec", lw=0, zorder=0)
        for eta in ETAS:
            ax.plot(xx, np.sqrt(eta) * xx, color=INK2, lw=1.0 if eta == 1 else 0.6,
                    ls="-" if eta == 1 else (0, (4, 3)), zorder=1)
        dd = te[~te["kl0"]]
        nz = dd[~dd["zero"]]
        noise, sig = nz[nz["noise"]], nz[~nz["noise"]]
        ax.plot(noise["x"], noise["ady"], "o", ms=2.6, mfc="none", mec=GREY, mew=0.6, zorder=2)
        sc = ax.scatter(sig["x"], sig["ady"], c=sig["r"], cmap="viridis", norm=norm, s=11,
                        edgecolors="white", linewidths=0.3, zorder=3)
        z = dd[dd["zero"]]
        sax.plot(z["x"], np.full(len(z), -0.5), "|", ms=4, mew=0.6, color=GREY)
        sax.text(0.01, 0.98, f"$\\Delta O = 0$: {int(te['zero'].sum())} edges",
                 transform=sax.transAxes, ha="left", va="top", fontsize=ss.TALK_FS_ANNOT,
                 color=INK2)
        for a in (ax, sax):
            a.set_xscale("log")
            a.set_xlim(x_lo, x_hi)
        ax.set_yscale("log")
        ax.set_ylim(y_lo, 1.0)
        sax.set_ylim(-1, 1)
        sax.set_yticks([])
        sax.spines["left"].set_visible(False)
        ax.tick_params(labelbottom=False)
        sax.set_xlabel(r"$\sqrt{\mathrm{KL}_Q/2}$")
        ax.set_ylabel(r"$|\Delta O|$, $\varphi_{\mathrm{EM}}$")
        h = [Line2D([], [], ls="", marker="o", ms=3.5, mfc="none", mec=GREY, mew=0.7,
                    label=r"$0 < |\Delta O| < 2\,$SE"),
             Patch(facecolor="#ececec", edgecolor="none", label="bound vacuous")]
        fig.legend(handles=h, loc="outside lower center", ncol=2, frameon=False,
                   handletextpad=0.4, columnspacing=1.0, fontsize=ss.TALK_FS_ANNOT)
        cb = fig.colorbar(sc, ax=[ax, sax], pad=0.01, fraction=0.05, aspect=25)
        cb.set_label(r"$r = |\Delta O| \,/\, \sqrt{\mathrm{KL}_Q/2}$")
        ticks = [v for v in (0.003, 0.01, 0.03, 0.1, 0.3) if vmin <= v <= vmax]
        cb.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
        cb.ax.minorticks_off()
        # line labels parallel to their lines, just above them near where they leave the axes
        # (after layout, so the on-screen angle is final)
        fig.canvas.draw()
        (x1, y1), (x2, y2) = ax.transData.transform([(0.1, 0.1), (1.0, 1.0)])
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        for eta in ETAS:
            xl = min(x_hi, 1 / np.sqrt(eta)) / 1.3
            txt = "bound" if eta == 1 else rf"$\eta={eta:g}$"
            ax.text(xl, np.sqrt(eta) * xl * 1.15, txt, fontsize=ss.TALK_FS_ANNOT, color=INK2,
                    rotation=ang, rotation_mode="anchor", ha="right", va="bottom", zorder=4)
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def main() -> int:
    import argparse

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", action="store_true",
                    help="only write fig_e4_prop4_v2a_slide (the slide version)")
    ap.add_argument("--talk", action="store_true",
                    help="only write fig_e4_prop4_v2a_talk (backup slide of presentation_slides)")
    args = ap.parse_args()
    e = load()
    if args.talk:
        for w in figure_talk(plt, e, REPO_ROOT / "figures"):
            print(f"wrote {w}")
        return 0
    if args.slide:
        for w in figure_slide(plt, e, REPO_ROOT / "figures"):
            print(f"wrote {w}")
        return 0
    out, vmin, vmax = figure(plt, e, REPO_ROOT / "figures")  # paper style (Figure 8)
    for w in out:
        print(f"wrote {w}")
    print(f"LogNorm {vmin:.5f} to {vmax:.5f}")
    for kind in ("t", "c"):
        d = e[e["kind"] == kind]
        print(f"{kind}-edges: {len(d)}; dO = 0: {int(d['zero'].sum())} (KL = 0 among them: "
              f"{int((d['zero'] & d['kl0']).sum())}); 0 < |dO| < 2 SE: {int(d['noise'].sum())}; "
              f"violations: {int(d['violation'].sum())}; vacuous: {int(d['vacuous'].sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
