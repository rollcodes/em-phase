"""Shared matplotlib settings for the ``*_paper`` figures (Figures 1-6 of
``latex-files/lesswrong_post.tex``), added 2026-12-14 for the post's figure layout pass.

- Every paper figure is drawn at its printed size: its width is a fraction of the post's
  ``\\textwidth`` (``TEXTWIDTH_PT``, read from the LaTeX log: A4 with 3 cm margins), and the post
  includes the PDF at exactly that width, so the scale is 1 and font sizes are real points.
- Sizes: text 8 pt, axis labels 8 pt, tick labels and legends 7 pt (in-plot notes 7 pt too),
  axes lines 0.6 pt, data lines 1.0-1.2 pt.
- Font: DejaVu Sans with mathtext's ``dejavusans`` set, as in the ``*_slide`` figures the post
  used before (the slide font, Fira Sans, is not installed). Colours are not set here: each
  figure keeps the colours of the code it comes from.
- Marker lines of Figures 1, 3 and 4 (``MARKERS``): t_rot solid grey, t_grad dashed black,
  t_KL orange dotted, t_O blue dashed; all at ``MARKER_LW``.
- Saved with constrained layout (or fixed axes positions) and without ``bbox_inches="tight"``,
  which would change the size; PDF without a creation date, so reruns are byte-stable, and a
  PNG for the LessWrong upload.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

TEXTWIDTH_PT = 426.79135  # \textwidth of lesswrong_post.tex (log, 2026-12-14)
TEX_PT = 1 / 72.27  # inches per TeX point
FS, FS_LABEL, FS_TICK, FS_LEGEND, FS_ANNOT = 8, 8, 7, 7, 7
AXES_LW = 0.6

# (fraction of \textwidth, height / width): the post includes each PDF at that fraction
SLOTS = {
    "fig_e0_medical_paper": (0.48, 0.75),   # Fig. 1, wrapfigure {r}{0.48\textwidth}
    "fig_e4_phase_paper": (0.90, 0.5625),   # Fig. 2, the slide version's 16:9 aspect
    "fig_e4_h1_paper": (1.00, 0.40),        # Fig. 3, full width, shared legend on top
    "fig_e4_prompts_paper": (1.00, 0.364),  # Fig. 4, full width, the slide version's aspect
    "fig_e2_all_paper": (0.48, 0.80),       # Fig. 5, left minipage
    "fig_e4_prop4_v3_paper": (0.48, 0.80),  # Fig. 6, right minipage (same size as Fig. 5)
    # Appendix B (added 2026-12-14; drawn by e2w_analysis.py, fig_e4_prop4_v2.py, fig_e6.py)
    "fig_e2w_medical_c1": (0.70, 0.60),     # Fig. 7, three rows, shared t-axis
    "fig_e4_prop4_v2a": (0.65, 0.80),       # Fig. 8, t-edges with the dO = 0 strip
    "fig_e6_control": (1.00, 0.70),         # Fig. 9, 3 rows x 4 columns
}

MARKER_LW = 1.0
MARKERS = {
    "t_rot": {"color": "#666666", "ls": "-"},
    "t_grad": {"color": "k", "ls": "--"},
    "t_KL": {"color": "#f47230", "ls": ":"},
    "t_O": {"color": "#257de0", "ls": "--"},
}


def rc() -> dict:
    return {
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": FS, "axes.titlesize": FS_LABEL, "axes.labelsize": FS_LABEL,
        "figure.titlesize": FS_LABEL, "figure.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
        "axes.linewidth": AXES_LW, "lines.linewidth": 1.0,
        "xtick.major.width": AXES_LW, "ytick.major.width": AXES_LW,
        "xtick.minor.width": 0.5 * AXES_LW, "ytick.minor.width": 0.5 * AXES_LW,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.3,
        "figure.constrained_layout.h_pad": 1.5 / 72, "figure.constrained_layout.w_pad": 1.5 / 72,
        "figure.constrained_layout.hspace": 0.02, "figure.constrained_layout.wspace": 0.02,
        "pdf.fonttype": 42, "savefig.dpi": 300,
    }


@contextmanager
def style(plt):
    """Apply the paper rcParams on top of whatever style the figure already uses."""
    with plt.rc_context(rc()):
        yield


def figsize(name: str) -> tuple[float, float]:
    frac, aspect = SLOTS[name]
    w = frac * TEXTWIDTH_PT * TEX_PT
    return w, aspect * w


def marker_kw(key: str, **kw) -> dict:
    return {**MARKERS[key], "lw": MARKER_LW, **kw}


def mark(ax, key: str, x: float, **kw):
    """Vertical line at ``x`` in the style of marker ``key``."""
    return ax.axvline(x, **marker_kw(key, **kw))


def save(fig, figdir: Path, name: str) -> list[str]:
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        p = figdir / f"{name}.{ext}"
        fig.savefig(p, **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
        out.append(str(p))
    return out
