"""E6 figure from ``data/e6/summary.json`` (``scripts/e6_analysis.py``), in the style of
``scripts/fig_e4.py``.

- ``fig_e6_control`` (Figure 9 of ``latex-files/lesswrong_post.tex``; paper style since
  2026-12-14): one column per c (5, 8, 13, 20). Top: O_EM(t) for the learned adapter L
  (E4's nodes) and each random direction R_k, with pointwise bands of +- 1.96 within-prompt SE
  (E4 decision 2); t_rot solid; the window W shaded where c is in W. Middle: mean coherence
  (E4 decision 1), the coherence threshold 50 dashed. Bottom: KL_Q(node || theta_0) from the first
  8 samples per prompt (log scale, +- 2 within-prompt SE).
Numbers only; nothing here interprets them.

    uv run python scripts/fig_e6.py        # redraw from data/e6/summary.json
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


L_COLOR = "#257de0"  # slot 1
R_COLORS = ["#f9b48f", "#f47230", "#8a3a12"]  # slot-2 hue, own ramp (as fig_e4's ORANGE_RAMP)


# Figure 9 of lesswrong_post.tex: the random arms in three muted greys with their own marker shapes
# (told apart in greyscale too), the learned arm in the blue of O (Figure 3)
R_STYLES = [{"color": "#a6a6a6", "marker": "s", "ms": 2.0},
            {"color": "#737373", "marker": "^", "ms": 2.5},
            {"color": "#3f3f3f", "marker": "D", "ms": 1.9}]


def fig_e6_control(plt, s: dict, figdir: Path) -> list[str]:
    """``fig_e6_control``, Figure 9 of lesswrong_post.tex (Appendix B, "A random-direction
    control"), in the post's paper style since 2026-12-14 (``paper_style``, slot
    ``fig_e6_control``; light grid as Figures 3-5). One column per c (5, 8, 13, 20), labelled
    inside the top panel. Top: O_EM(t) for the learned adapter (E4's nodes) and each random
    direction R_k, with pointwise bands of +- 1.96 within-prompt SE (E4 decision 2). Middle: mean
    coherence (E4 decision 1), the coherence threshold 50 thin grey dashed. Bottom:
    KL_Q(node || theta_0) from the first 8 samples per prompt (log scale, +- 2 within-prompt SE).
    t_rot in its paper marker style; the window W shaded where c is in W. Legend (the four arms)
    above the panels; no title (the key is in the post's caption). Also rewrites
    ``fig_e6_captions.md``."""
    import paper_style as ps
    from fig_e4 import SLOT
    from make_figures import INK, style

    name = "fig_e6_control"
    nd = {k: np.asarray(v) for k, v in s["nodes"].items()}
    cs = [float(c) for c in s["grid"]["c"]]
    arms = ["L"] + [f"R{k}" for k in s["grid"]["k"]]
    wt, wc = s["grid"]["window_t"], [float(c) for c in s["grid"]["window_c"]]
    with plt.rc_context():
        style(plt)
        with ps.style(plt):
            fig, axes = plt.subplots(3, len(cs), figsize=ps.figsize(name), sharex=True,
                                     sharey="row", layout="constrained", squeeze=False)
            for j, c in enumerate(cs):
                for r in range(3):
                    ax = axes[r, j]
                    if c in wc:
                        ax.axvspan(min(wt), max(wt), color="#f2f2f2", zorder=0, lw=0)
                    ps.mark(ax, "t_rot", s["t_rot"], zorder=1)
                axes[1, j].axhline(50, color="#9c9c9c", lw=0.6, ls="--", zorder=1)
                for i, a in enumerate(arms):
                    m = (nd["arm"] == a) & (nd["c"] == c)
                    o = np.argsort(nd["t"][m])
                    t = nd["t"][m][o]
                    if a == "L":
                        st = {"color": SLOT["blue"], "marker": "o", "ms": 2.2}
                        lw, z, lab = 1.0, 4, "learned"
                    else:
                        st = R_STYLES[(i - 1) % len(R_STYLES)]
                        lw, z, lab = 0.8, 3, rf"random $R_{a[1:]}$"
                    O, se = nd["O_em"][m][o], nd["O_em_se"][m][o]
                    axes[0, j].fill_between(t, np.clip(O - 1.96 * se, 0, None), O + 1.96 * se,
                                            color=st["color"], alpha=0.2, lw=0, zorder=2)
                    axes[0, j].plot(t, O, lw=lw, label=lab, zorder=z, **st)
                    axes[1, j].plot(t, nd["mean_coherence"][m][o], lw=lw, zorder=z, **st)
                    kl, kse = nd["kl_q"][m][o], nd["kl_q_se"][m][o]
                    axes[2, j].errorbar(t, kl, yerr=2 * kse, lw=lw, capsize=0, elinewidth=0.5,
                                        zorder=z, **st)
                axes[2, j].set_yscale("log")
                axes[0, j].text(0.04, 0.93, rf"$c = {c:g}$", transform=axes[0, j].transAxes,
                                ha="left", va="top", fontsize=ps.FS_LABEL, fontweight="bold",
                                color=INK, zorder=6)
            axes[0, 0].set_ylim(bottom=0)
            axes[0, 0].set_xticks([100, 150, 200])
            axes[0, 0].set_ylabel(r"EM rate $O$")
            axes[1, 0].set_ylabel("mean coherence")
            axes[2, 0].set_ylabel(r"$\mathrm{KL}_Q(p_{\theta(t,c)}\,\|\,p_{\theta_0})$" + "\n(nats)")
            fig.supxlabel(r"training step $t$")
            h, lab = axes[0, 0].get_legend_handles_labels()
            fig.legend(h, lab, loc="outside upper center", ncol=4, frameon=False,
                       columnspacing=1.6, handlelength=2.0, borderaxespad=0.1)
            out = ps.save(fig, Path(figdir), name)
            plt.close(fig)
    out.append(write_captions(s, Path(figdir)))
    return out


def fig_e6_control_talk(plt, s: dict, figdir: Path) -> list[str]:
    """``fig_e6_control_talk`` (added 2026-12-08): ``fig_e6_control`` for the backup slide of
    presentation_slides.tex, at its placed size (``slide_style.TALK_SLOTS``), talk fonts, no
    title, arms labelled "learned", "R1"-"R3" (no experiment labels), t_rot in its marker style,
    the coherence threshold 50 as a thin grey line (dashed is t_grad's style). The slide carries
    the key."""
    import slide_style as ss

    name = "fig_e6_control_talk"
    nd = {k: np.asarray(v) for k, v in s["nodes"].items()}
    cs = [float(c) for c in s["grid"]["c"]]
    arms = ["L"] + [f"R{k}" for k in s["grid"]["k"]]
    wt, wc = s["grid"]["window_t"], [float(c) for c in s["grid"]["window_c"]]
    with ss.talk_style(plt):
        fig, axes = plt.subplots(3, len(cs), figsize=ss.talk_figsize(name), sharex=True,
                                 sharey="row", layout="constrained", squeeze=False)
        for j, c in enumerate(cs):
            for i, a in enumerate(arms):
                m = (nd["arm"] == a) & (nd["c"] == c)
                o = np.argsort(nd["t"][m])
                t = nd["t"][m][o]
                col = L_COLOR if a == "L" else R_COLORS[(i - 1) % len(R_COLORS)]
                lab = "learned" if a == "L" else f"$R_{a[1:]}$"
                z = 4 if a == "L" else 3
                O, se = nd["O_em"][m][o], nd["O_em_se"][m][o]
                axes[0, j].fill_between(t, np.clip(O - 1.96 * se, 0, None), O + 1.96 * se,
                                        color=col, alpha=0.15, lw=0, zorder=2)
                axes[0, j].plot(t, O, color=col, marker="o", ms=1.6, lw=0.9, label=lab, zorder=z)
                axes[1, j].plot(t, nd["mean_coherence"][m][o], color=col, marker="o", ms=1.6,
                                lw=0.9, zorder=z)
                kl, kse = nd["kl_q"][m][o], nd["kl_q_se"][m][o]
                axes[2, j].errorbar(t, kl, yerr=2 * kse, color=col, marker="o", ms=1.6, lw=0.9,
                                    capsize=0, elinewidth=0.5, zorder=z)
            axes[0, j].set_title(f"$c = {c:g}$" + (" ($W$)" if c in wc else ""),
                                 fontsize=ss.TALK_FS_TICK)
            for r in range(3):
                ax = axes[r, j]
                ax.grid(False)
                if c in wc:
                    ax.axvspan(min(wt), max(wt), color="#f2f2f2", zorder=0, lw=0)
                ss.mark(ax, "t_rot", s["t_rot"], zorder=1)
            axes[1, j].axhline(50, color="#9c9c9c", lw=0.6)
            axes[2, j].set_yscale("log")
            axes[2, j].set_xticks([100, 200])
        axes[0, 0].set_ylabel(r"$O_{\mathrm{EM}}$")
        axes[1, 0].set_ylabel("coherence")
        axes[2, 0].set_ylabel(r"$\mathrm{KL}_Q(\cdot\,\|\,\theta_0)$")
        axes[0, 0].set_ylim(bottom=0)
        fig.supxlabel(r"training step $t$")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside upper center", ncol=4, frameon=False,
                   handlelength=1.4, columnspacing=1.0, borderaxespad=0.1)
        out = ss.save(fig, Path(figdir), name)
        plt.close(fig)
    return out


def write_captions(s: dict, figdir: Path) -> str:
    p = s["primary"]["pooled"]
    lines = ["# E6 figure captions", "",
             "**fig_e6_control.** Random-direction control (README §5, \"E6\"), medical run. One "
             "column per c. Top: O_EM(t), the share of the 256 samples (8 prompts x 32) with "
             "phi_EM = 1, for the learned adapter L (E4's nodes) and for each R_k, where b_t is "
             "replaced by ||b_t|| u_k with a fixed random unit direction u_k orthogonal to the first "
             "two PCs of the stacked b_t; bands are +- 1.96 within-prompt SE. Middle: mean coherence "
             "(Q-mean of E[coherent] over non-refused rubrics); dashed: 50. Bottom: KL_Q(node || "
             "theta_0) from the first 8 samples per prompt (chain-rule, strict fp32), +- 2 SE, log "
             f"scale. Vertical line: t_rot = {s['t_rot']}; shaded: the window W "
             f"({s['grid']['window_t'][0]}-{s['grid']['window_t'][-1]} at c in "
             f"{s['grid']['window_c']}). Primary (pooled over W and k): D1 = {p['D1']:+.4f}, D2 = "
             f"{'null' if p['D2'] is None else format(p['D2'], '+.4f')}; verdict {p['verdict']}.", ""]
    path = figdir / "fig_e6_captions.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


if __name__ == "__main__":
    import json
    import sys

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_figures import style

    from emphase.config import REPO_ROOT

    style(plt)
    s = json.loads((REPO_ROOT / "data" / "e6" / "summary.json").read_text(encoding="utf-8"))
    if "--talk" in sys.argv[1:]:  # only fig_e6_control_talk (presentation_slides backup)
        for f in fig_e6_control_talk(plt, s, REPO_ROOT / "figures"):
            print(f"wrote {f}")
        raise SystemExit(0)
    for f in fig_e6_control(plt, s, REPO_ROOT / "figures"):
        print(f"wrote {f}")
