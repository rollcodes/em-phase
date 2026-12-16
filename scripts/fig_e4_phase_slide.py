"""Presentation version of the top panel of Fig. 1 (``fig_e4_phase``): O(t, c) with phi_EM.
``fig_e4.py`` and ``fig_e4_phase`` are untouched; outputs carry the suffix ``_slide``.

- Colour: white at 0 to dark blue at the maximum of O (linear); colourbar "EM rate O(t,c)".
- Hatched: every node with mean coherence < 50, where mean coherence is ``nodes.mean_coherence``
  in ``data/e4/summary.json``, the column the c*(t) rule uses (``analysis.c_star``; checked here
  by recomputing c*(t) from it).
- c*(t) as dots and a step line, as in Fig. 1; solid line at t_rot; thin dashed lines at t = 140
  and 240 (the 5-step part of the t-grid). Cells are node-centred, the c-axis categorical.
- No title; 16:9 (13.33 x 7.5 in); fonts 20 pt (axis labels 23 pt), i.e. the earlier 14/16 pt
  two steps up on matplotlib's x1.2 font scale; PDF and PNG at 300 dpi. Formulas in mathtext.

    uv run python scripts/fig_e4_phase_slide.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fig_e4 import _t_edges  # noqa: E402

from emphase.analysis import c_star  # noqa: E402
from emphase.config import REPO_ROOT  # noqa: E402

INK, INK2 = "#191919", "#666666"
WHITE_BLUE = ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]
HATCH, HATCH_COLOR = "///", "#3d3d3d"
COH_MIN = 50.0
WINDOW = (140, 240)
SIZE = (40 / 3, 7.5)  # 16:9, 4000 x 2250 px at 300 dpi
FS, FS_LABEL = 20, 23  # 14 and 16 pt, two steps up (x1.2 each)


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    s = json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    nodes = pd.DataFrame(s["nodes"])
    cs = s["cs"]
    ts = np.array(sorted(nodes["t"].unique()))
    t_rot = s["t_rot"]

    # the coherence column is the one c*(t) uses: recompute c*(t) from it and compare
    cst = c_star(nodes.pivot(index="t", columns="c", values="O_em"),
                 nodes.pivot(index="t", columns="c", values="mean_coherence"))
    ref = s["phi"]["em"]["c_star"]
    assert cst.index.astype(int).tolist() == ref["t"]
    assert [None if np.isnan(v) else float(v) for v in cst] == ref["c_star"]
    assert nodes["mean_coherence"].notna().all()

    O = np.full((len(cs), len(ts)), np.nan)
    COH = np.full((len(cs), len(ts)), np.nan)
    for t, c, o, h in zip(nodes["t"], nodes["c"], nodes["O_em"], nodes["mean_coherence"]):
        i, j = cs.index(c), int(np.searchsorted(ts, t))
        O[i, j], COH[i, j] = o, h
    assert np.isfinite(O).all()

    rc = {"font.size": FS, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS,
          "ytick.labelsize": FS, "legend.fontsize": FS, "axes.edgecolor": INK2,
          "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
          "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
          "hatch.linewidth": 1.1, "figure.facecolor": "white", "pdf.fonttype": 42,
          "mathtext.fontset": "dejavusans", "savefig.dpi": 300}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
        xe = _t_edges(ts)
        ye = np.arange(len(cs) + 1) - 0.5
        cmap = LinearSegmentedColormap.from_list("white_blue", WHITE_BLUE)
        # rasterised (at 300 dpi) so PDF viewers draw no hairline seams between cells;
        # hatching, lines and text stay vector
        m = ax.pcolormesh(xe, ye, O, cmap=cmap, vmin=0, vmax=float(O.max()), shading="flat",
                          rasterized=True)
        cb = fig.colorbar(m, ax=ax, pad=0.015, fraction=0.04)
        cb.solids.set_rasterized(True)
        cb.set_label(r"EM rate $O(t,c)$", fontsize=FS_LABEL)
        cb.ax.tick_params(labelsize=FS)
        cb.outline.set_edgecolor(INK2)

        hatched = []
        for i, c in enumerate(cs):
            for j, t in enumerate(ts):
                if COH[i, j] < COH_MIN:
                    ax.add_patch(Rectangle((xe[j], i - 0.5), xe[j + 1] - xe[j], 1.0,
                                           facecolor="none", edgecolor=HATCH_COLOR, lw=0,
                                           hatch=HATCH, zorder=2))
                    hatched.append((int(t), c, float(COH[i, j])))

        xs = [t for t, v in zip(ref["t"], ref["c_star"]) if v is not None]
        ys = [cs.index(v) for v in ref["c_star"] if v is not None]
        ax.step(xs, ys, where="mid", color=INK, lw=2.0, zorder=4)
        ax.plot(xs, ys, "o", ms=8, color=INK, mec="white", mew=1.2, zorder=5)

        ax.axvline(t_rot, color=INK, lw=2.0, zorder=3)
        ax.text(t_rot + 3, 0, rf"$t_{{\mathrm{{rot}}}}={t_rot}$", ha="left", va="center",
                fontsize=FS, color=INK, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
        for x in WINDOW:
            ax.axvline(x, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=3)
        # "5-step grid": a bracket over the axes from t = 140 to 240
        y_br = len(cs) - 0.5 + 0.18
        ax.plot([WINDOW[0], WINDOW[0], WINDOW[1], WINDOW[1]],
                [y_br - 0.1, y_br, y_br, y_br - 0.1], color=INK2, lw=1.0, clip_on=False)
        ax.text(sum(WINDOW) / 2, y_br + 0.04, "5-step grid", ha="center", va="bottom",
                fontsize=FS, color=INK2, clip_on=False)

        ax.set_xlim(xe[0], xe[-1])
        ax.set_ylim(-0.5, len(cs) - 0.5)
        ax.set_yticks(range(len(cs)), [f"{c:g}" for c in cs])
        ax.set_ylabel(r"adapter scale $c$")
        ax.set_xlabel(r"training step $t$")
        handles = [Line2D([], [], color=INK, lw=2.0, marker="o", ms=8, mec="white", mew=1.2,
                          label=r"$c^*(t)$"),
                   Patch(facecolor="white", edgecolor=HATCH_COLOR, hatch=HATCH, lw=0.8,
                         label=r"mean coherence $< 50$")]
        # lower left: rows c = 1..3 are empty for t < 190 (upper left would cover hatching)
        ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.92,
                  edgecolor="none", borderaxespad=0.6)

        figdir = REPO_ROOT / "figures"
        out = []
        for ext in ("pdf", "png"):
            p = figdir / f"fig_e4_phase_slide.{ext}"
            fig.savefig(p, dpi=300)
            out.append(p)
        plt.close(fig)

    for p in out:
        print(f"wrote {p}")
    print(f"hatched nodes (mean coherence < {COH_MIN:g}): {len(hatched)}")
    for c in cs:
        row = [(t, h) for t, cc, h in hatched if cc == c]
        if row:
            print(f"  c = {c:g} ({len(row)}): " + ", ".join(f"{t}" for t, _ in row))
    return 0


# ----------------------------------------------------------------------------- talk versions
def _load():
    """O(t, c), mean coherence and c*(t) from ``data/e4/summary.json`` (as in ``main``)."""
    s = json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    nodes = pd.DataFrame(s["nodes"])
    cs = s["cs"]
    ts = np.array(sorted(nodes["t"].unique()))
    cst = c_star(nodes.pivot(index="t", columns="c", values="O_em"),
                 nodes.pivot(index="t", columns="c", values="mean_coherence"))
    ref = s["phi"]["em"]["c_star"]
    assert cst.index.astype(int).tolist() == ref["t"]
    assert [None if np.isnan(v) else float(v) for v in cst] == ref["c_star"]
    O = np.full((len(cs), len(ts)), np.nan)
    COH = np.full((len(cs), len(ts)), np.nan)
    for t, c, o, h in zip(nodes["t"], nodes["c"], nodes["O_em"], nodes["mean_coherence"]):
        i, j = cs.index(c), int(np.searchsorted(ts, t))
        O[i, j], COH[i, j] = o, h
    return s, cs, ts, O, COH, ref


def talk(small: bool = False) -> list[str]:
    """``fig_e4_phase_talk`` (phase-diagram slide) or, with ``small``, ``fig_e4_phase_talk_small``
    (closing slide): the same heatmap at the size it is placed at (``slide_style.TALK_SLOTS``,
    scale 1), talk fonts. Changes against ``fig_e4_phase_slide`` (2026-12-08):

    - nodes never sampled would be drawn grey and the t-axis cropped to the sampled range if
      t < 150 were unsampled; the grid has all 273 nodes (39 t x 7 c, t = 0..460, also t < 150),
      so no cell is grey and the axis is not cropped (checked below);
    - the t_rot label sits above the axes (outside the data), the line runs up to it;
    - the legend sits under the axes (inside it would reach the t_rot line at this size);
    - the small version keeps heatmap, hatching, c*(t) and t_rot only (no legend, bracket).
    (An overlay of H3's prediction, a grey dashed line labelled "H3", was removed again on
    2026-12-08.)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    import slide_style as ss

    s, cs, ts, O, COH, ref = _load()
    t_rot = s["t_rot"]
    unsampled = ~np.isfinite(O)
    assert not unsampled.any() and ts.min() == 0 and (ts < 150).sum() > 0  # nothing to grey/crop
    name = "fig_e4_phase_talk_small" if small else "fig_e4_phase_talk"
    rc = {"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
          "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": False, "hatch.linewidth": 0.5,
          "figure.facecolor": "white"}
    with plt.rc_context(rc), ss.talk_style(plt):
        fig, ax = plt.subplots(figsize=ss.talk_figsize(name), layout="constrained")
        xe = _t_edges(ts)
        ye = np.arange(len(cs) + 1) - 0.5
        cmap = LinearSegmentedColormap.from_list("white_blue", WHITE_BLUE)
        m = ax.pcolormesh(xe, ye, O, cmap=cmap, vmin=0, vmax=float(O.max()), shading="flat",
                          rasterized=True)
        cb = fig.colorbar(m, ax=ax, pad=0.015, fraction=0.05, aspect=22 if not small else 14)
        cb.solids.set_rasterized(True)
        cb.set_label(r"EM rate $O(t,c)$")
        cb.outline.set_edgecolor(INK2)
        if small:
            cb.set_ticks([0, 0.1, 0.2, 0.3])
        for i in range(len(cs)):
            for j in range(len(ts)):
                if COH[i, j] < COH_MIN:
                    ax.add_patch(Rectangle((xe[j], i - 0.5), xe[j + 1] - xe[j], 1.0,
                                           facecolor="none", edgecolor=HATCH_COLOR, lw=0,
                                           hatch=HATCH, zorder=2))
        xs = [t for t, v in zip(ref["t"], ref["c_star"]) if v is not None]
        ys = [cs.index(v) for v in ref["c_star"] if v is not None]
        lw_c, ms_c = (1.2, 3.5) if not small else (1.0, 2.6)
        ax.step(xs, ys, where="mid", color=INK, lw=lw_c, zorder=4)
        ax.plot(xs, ys, "o", ms=ms_c, color=INK, mec="white", mew=0.6, zorder=5)
        top = len(cs) - 0.5
        # t_rot: line through the grid and up to a label above the axes (outside the data)
        ax.axvline(t_rot, color=INK, lw=1.0, zorder=3)
        if not small:
            y_lab = top + 0.95
            ax.plot([t_rot, t_rot], [top, y_lab - 0.12], color=INK, lw=1.0, clip_on=False)
            ax.text(t_rot, y_lab, rf"$t_{{\mathrm{{rot}}}}={t_rot}$", ha="center", va="bottom",
                    fontsize=ss.TALK_FS_ANNOT, color=INK, clip_on=False)
            for x in WINDOW:
                ax.axvline(x, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=3)
            # "5-step grid": bracket over the axes from t = 140 to 240, label to its right
            y_br = top + 0.25
            ax.plot([WINDOW[0], WINDOW[0], WINDOW[1], WINDOW[1]],
                    [y_br - 0.12, y_br, y_br, y_br - 0.12], color=INK2, lw=0.6, clip_on=False)
            ax.text(WINDOW[1] + 6, y_br, "5-step grid", ha="left", va="center",
                    fontsize=ss.TALK_FS_ANNOT, color=INK2, clip_on=False)
        else:
            ax.text(t_rot + 5, top + 0.12, r"$t_{\mathrm{rot}}$", ha="left", va="bottom",
                    fontsize=ss.TALK_FS_ANNOT, color=INK, clip_on=False)
        ax.set_xlim(xe[0], xe[-1])
        ax.set_ylim(-0.5, top)
        ax.set_yticks(range(len(cs)), [f"{c:g}" for c in cs])
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_ylabel(r"adapter scale $c$")
        ax.set_xlabel(r"training step $t$")
        if not small:
            handles = [Line2D([], [], color=INK, lw=lw_c, marker="o", ms=ms_c, mec="white",
                              mew=0.6, label=r"$c^*(t)$"),
                       Patch(facecolor="white", edgecolor=HATCH_COLOR, hatch=HATCH, lw=0.6,
                             label=r"mean coherence $< 50$")]
            # under the axes: inside, it would reach the t_rot line at this size
            fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False,
                       handlelength=1.6, columnspacing=1.5, borderaxespad=0.1,
                       fontsize=ss.TALK_FS_ANNOT)
        out = ss.save(fig, REPO_ROOT / "figures", name)
        plt.close(fig)
    return out


if __name__ == "__main__":
    if "--talk" in sys.argv[1:]:
        # only the talk versions (fig_e4_phase_talk, fig_e4_phase_talk_small); nothing else
        for f in talk() + talk(small=True):
            print(f"wrote {f}")
        sys.exit(0)
    sys.exit(main())

