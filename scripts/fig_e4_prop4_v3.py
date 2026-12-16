"""Proposition 4 at a glance (talk slide ``H2 and the Proposition 4 check``), phi_EM only.

The detailed version (``fig_e4_prop4_v2a``: eta lines, colour by r, SE classes, dO = 0 strip)
moved to a backup slide; this one makes a single point: every grid edge lies below the diagonal
|dO| = sqrt(KL_Q / 2), so Proposition 4 holds on all 500 edges, without even using the 2 SE
allowance of the pre-registered check.

- Log-log, x = sqrt(KL_Q / 2), y = |dO|, y capped at 1; t-edges filled, c-edges open.
- Above the diagonal shaded (the region Proposition 4 forbids) and labelled with its count (0).
- x > 1 lightly shaded: the bound exceeds 1 there and holds trivially.
- Edges with dO = 0 (163, among them the 6 c-edges with KL_Q = 0) have no place on a log axis;
  the footnote gives their count. They satisfy the bound trivially.

Drawn at its size on the slide (``slide_style``, slot ``fig_e4_prop4_v3_slide``). Data and
cross-checks as in ``fig_e4_prop4_v2.load``.

    uv run python scripts/fig_e4_prop4_v3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emphase.config import REPO_ROOT  # noqa: E402
from fig_e4_prop4_v2 import load  # noqa: E402

INK, INK2 = "#1B2430", "#5B6573"
ACCENT, WARM, TEAL = "#1D4E89", "#C8553D", "#1B7F79"
NAME = "fig_e4_prop4_v3_slide"


def figure(plt, e, figdir: Path, talk: bool = False) -> list[str]:
    """``talk=True`` (added 2026-12-08): ``fig_e4_prop4_v3_talk`` for presentation_slides.tex, at
    its placed size (``slide_style.TALK_SLOTS``), talk fonts, legend "t-edges with dO != 0 (n)"
    and "c-edges with dO != 0 (n)"; otherwise unchanged."""
    import slide_style as ss
    from matplotlib.lines import Line2D

    name = "fig_e4_prop4_v3_talk" if talk else NAME
    style = ss.talk_style(plt) if talk else ss.style(plt)
    fs_annot = ss.TALK_FS_ANNOT if talk else ss.FS_ANNOT

    pos = e[~e["kl0"] & ~e["zero"]]
    n_above = int((e["ady"] > e["x"]).sum())
    assert n_above == 0 and int(e["violation"].sum()) == 0
    x_lo, x_hi = 0.06, 5.0
    y_lo, y_hi = 1.3e-3, 1.0
    rc = {"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
          "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": False}
    with plt.rc_context(rc), style:
        fig, ax = plt.subplots(figsize=ss.talk_figsize(name) if talk else ss.figsize(NAME),
                               layout="constrained")
        xx = np.geomspace(x_lo, x_hi, 200)
        # forbidden region: |dO| > sqrt(KL_Q / 2)
        ax.fill_between(xx, np.minimum(xx, y_hi), y_hi, color=WARM, alpha=0.13, lw=0, zorder=0)
        # trivial region: bound > 1
        ax.axvspan(1, x_hi, color="#eef0f3", lw=0, zorder=0)
        ax.plot(xx, xx, color=WARM, lw=1.3, zorder=2)
        # ax.text(0.075, 0.9, f"forbidden by Prop. 4:\n{n_above} of {len(e)} edges",
        #         color=WARM, fontsize=ss.FS_LABEL, fontweight="bold", ha="left", va="top",
        #         linespacing=1.15)
        ax.text(1.1, 1.25 * y_lo, "bound > 1: trivial", color=INK2, fontsize=fs_annot,
                ha="left", va="bottom")

        te, ce = pos[pos["kind"] == "t"], pos[pos["kind"] == "c"]
        ax.scatter(ce["x"], ce["ady"], s=9, facecolors="none", edgecolors=TEAL,
                   linewidths=0.6, zorder=3)
        ax.scatter(te["x"], te["ady"], s=9, color=ACCENT, edgecolors="white",
                   linewidths=0.25, zorder=4)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel(r"bound $\sqrt{\mathrm{KL}_Q/2}$ (judge-free)")
        ax.set_ylabel(r"$|\Delta O|$ per grid edge ($\varphi_{\mathrm{EM}}$)")
        what = r" with $\Delta O \neq 0$" if talk else ""
        h = [Line2D([], [], ls="", marker="o", ms=3.5, color=ACCENT,
                    label=f"$t$-edges{what} ({len(te)})"),
             Line2D([], [], ls="", marker="o", ms=3.5, mfc="none", mec=TEAL, mew=0.7,
                    label=f"$c$-edges{what} ({len(ce)})")]
        if talk:  # the longer labels would reach the diagonal inside the axes
            fig.legend(handles=h, loc="outside upper right", ncol=1, frameon=False,
                       handletextpad=0.2, borderaxespad=0.1, fontsize=ss.TALK_FS_TICK)
        else:
            ax.legend(handles=h, loc="upper right", frameon=False, handletextpad=0.2,
                      borderaxespad=0.2)
        n_zero = int(e["zero"].sum())
        # ax.text(1.0, -0.2, f"+ {n_zero} edges with $\\Delta O = 0$ (not on log axis)",
        #         transform=ax.transAxes, ha="right", va="top", fontsize=ss.FS_ANNOT, color=INK2)
        # label along the diagonal, rotated to its on-screen angle (after layout)
        fig.canvas.draw()
        (x1, y1), (x2, y2) = ax.transData.transform([(0.2, 0.2), (0.6, 0.6)])
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # talk: further left, clear of the (longer) legend in the upper right
        x_lab = 0.19 if talk else 0.42
        ax.text(x_lab, x_lab / 1.45, r"$|\Delta O| = \sqrt{\mathrm{KL}_Q/2}$", rotation=ang,
                rotation_mode="anchor", color=WARM,
                fontsize=ss.TALK_FS_ANNOT if talk else ss.FS_TICK, ha="center", va="top")
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = load()
    talk = "--talk" in sys.argv[1:]  # only fig_e4_prop4_v3_talk (presentation_slides)
    for w in figure(plt, e, REPO_ROOT / "figures", talk=talk):
        print(f"wrote {w}")
    pos = e[~e["kl0"] & ~e["zero"]]
    print(f"edges {len(e)}; drawn {len(pos)}; dO = 0: {int(e['zero'].sum())}; above diagonal: "
          f"{int((e['ady'] > e['x']).sum())}; max r {pos['r'].max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
