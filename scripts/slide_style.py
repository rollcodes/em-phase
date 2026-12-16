"""Shared matplotlib settings for the talk's ``*_slide`` figures (``latex files/presentation_slides.tex``).

Every slide figure is drawn at the size it has on its slide: ``SLOTS`` holds the width and height
in TeX points, measured in a test build of the slides (figure replaced by a rule; the height is
what the frame leaves after its other elements). The slide includes the PDF at exactly that width
(``\\linewidth`` or ``\\textwidth``), so the scale factor is 1 and font sizes are real points.

- Minimum sizes at that scale: tick labels 8 pt, axis labels and panel titles 9 pt, in-plot
  annotations 7 pt.
- Fonts: the slide font (Fira Sans) is used if matplotlib can find it; it is not installed here
  (the slide build itself falls back to Latin Modern Sans), so text is DejaVu Sans and maths is
  mathtext's ``dejavusans``, which match each other.
- Saved with constrained layout and without ``bbox_inches="tight"``, which would change the size.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

TEX_PT = 1 / 72.27  # inches per TeX point
FS_TICK, FS_LABEL, FS_ANNOT = 8, 9, 7
# smaller text for the figures that use ``style(plt, small=True)`` (H1 and per-prompt slides,
# 2026-12-06: bigger plots, slightly smaller text)
FS_TICK_S, FS_LABEL_S, FS_ANNOT_S = 7, 8, 6

# (width, height) in TeX pt, measured 2026-12-06 from presentation_slides.tex
# (\textwidth = 398.34 pt, \textheight = 227.62 pt)
SLOTS = {
    "fig_e0_medical_slide": (246.97, 170.0),    # E0, left column (0.62), between two captions
    "fig_e2_all_slide": (246.97, 194.5),        # E2, left column (0.62), under the caption line
    "fig_e4_phase_slide": (250.96, 184.0),      # E4 phase diagram, left column (0.63), above caption
    "fig_e4_h1_slide": (398.34, 140.0),         # H1, full width, above the table
    "fig_e4_prop4_v2a_slide": (398.34, 109.5),  # H2, full width, above caption and two bullet columns
    "fig_e4_prompts_slide": (398.34, 145.0),    # per prompt, full width (cap 0.64\textheight = 145.7)
    "fig_e4_prop4_v3_slide": (239.0, 195.0),    # H2, left column (0.6), Prop. 4 at a glance
}


def font_family() -> str:
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    return "Fira Sans" if "Fira Sans" in names else "DejaVu Sans"


def rc(small: bool = False) -> dict:
    tick, label = (FS_TICK_S, FS_LABEL_S) if small else (FS_TICK, FS_LABEL)
    return {
        "font.family": "sans-serif", "font.sans-serif": [font_family(), "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": label, "axes.titlesize": label, "axes.labelsize": label,
        "figure.titlesize": label, "figure.labelsize": label,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "legend.fontsize": tick,
        "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "figure.constrained_layout.h_pad": 1.5 / 72, "figure.constrained_layout.w_pad": 1.5 / 72,
        "figure.constrained_layout.hspace": 0.02, "figure.constrained_layout.wspace": 0.02,
        "pdf.fonttype": 42, "savefig.dpi": 300,
    }


@contextmanager
def style(plt, small: bool = False):
    """Apply the shared slide rcParams (on top of whatever style the figure already uses);
    ``small=True`` uses the smaller font sizes ``FS_*_S``."""
    with plt.rc_context(rc(small)):
        yield


def figsize(name: str) -> tuple[float, float]:
    w, h = SLOTS[name]
    return w * TEX_PT, h * TEX_PT


def save(fig, figdir: Path, name: str) -> list[str]:
    """PDF (no creation date, so reruns are byte-stable) and PNG at the figure's own size."""
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        p = figdir / f"{name}.{ext}"
        fig.savefig(p, **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
        out.append(str(p))
    return out


# ----------------------------------------------------------------------------- talk versions
# Added 2026-12-08 (branch slides-review): the ``*_talk`` figures of presentation_slides.tex.
# Same data as the ``*_slide`` figures (which, with ``rc``/``SLOTS`` above, are unchanged: the
# LessWrong draft uses them). Rules:
# - drawn at the size they are placed at (``TALK_SLOTS``; the slide includes them at that width,
#   so the scale is 1 and font sizes are real points): tick labels and annotations 8 pt, axis
#   labels 9 pt;
# - text in the slides' sans font: Latin Modern Sans (Fira Sans is not installed, so the slide
#   build uses Latin Modern Sans), taken from the TeX installation via kpsewhich and converted to
#   TrueType for embedding; every symbol in mathtext with the Computer Modern set, as the slides'
#   maths;
# - no titles; one fixed colour + line style per marker (``MARKERS``). The slides draw the same
#   samples in their keys (``\mkey`` in presentation_slides.tex: same colours, same dash lengths
#   in pt at line width ``MARKER_LW``).

TALK_FS_TICK, TALK_FS_LABEL, TALK_FS_ANNOT = 8, 9, 8

# (width, height) in TeX pt; \textwidth = 398.34 pt. Widths are the slide's column widths.
TALK_SLOTS = {
    "fig_e0_medical_talk": (223.07, 110.0),       # S "turns once", left column (0.56), above table
    "fig_e2_all_talk": (239.0, 165.0),            # S "KL speed", left column (0.60)
    "fig_e4_phase_talk": (266.89, 190.0),         # S "Phase diagram", left column (0.67)
    "fig_e4_phase_talk_small": (195.0, 112.0),    # S "Thank you", left column
    "fig_e4_h1_talk": (398.34, 122.0),            # S "markers don't coincide", full width
    "fig_e4_prop4_v3_talk": (239.0, 190.0),       # S "KL bound always holds", left column (0.6)
    "fig_e4_prompts_talk": (398.34, 140.0),       # S "Per-prompt steps", full width
    "fig_e4_prop4_v2a_talk": (219.09, 196.0),     # backup "finite-step bound check", left (0.55)
    "fig_e6_control_talk": (227.05, 184.0),       # backup "random-direction control", left (0.57)
    "fig_e2w_medical_c1_talk": (175.27, 176.0),   # backup "windowed dissimilarity", left (0.44)
}

MARKER_LW = 1.2
# dash patterns as (on, off, ...) lengths in pt at line width MARKER_LW; None = solid
MARKERS = {
    "t_rot": {"color": "#1B2430", "pattern": None, "label": r"$t_{\mathrm{rot}}$"},
    "t_grad": {"color": "#5B6573", "pattern": (4.0, 2.0), "label": r"$t_{\mathrm{grad}}$"},
    "t_KL": {"color": "#C4541C", "pattern": (1.2, 1.8), "label": r"$t_{\mathrm{KL}}$"},
    "t_O": {"color": "#1757AC", "pattern": (6.0, 1.8, 1.2, 1.8), "label": r"$t_O$"},
}


def marker_kw(key: str, **kw) -> dict:
    """Line properties of marker ``key`` (matplotlib scales dash lengths by the line width, so
    the pattern is divided by it here)."""
    m = MARKERS[key]
    ls = "-" if m["pattern"] is None else (0, tuple(v / MARKER_LW for v in m["pattern"]))
    return {"color": m["color"], "ls": ls, "lw": MARKER_LW, **kw}


def mark(ax, key: str, x: float, **kw):
    """Vertical line at ``x`` in the style of marker ``key``."""
    return ax.axvline(x, **marker_kw(key, **kw))


def _otf_to_ttf(src: Path, dst: Path) -> None:
    """Convert a CFF-based OpenType font to TrueType outlines (fontTools' otf2ttf recipe:
    cubic to quadratic curves, max error 1 font unit), so that matplotlib's Type 42 embedding is
    a valid TrueType font."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    f = TTFont(str(src))
    order = f.getGlyphOrder()
    gs = f.getGlyphSet()
    glyphs = {}
    for g in order:
        pen = TTGlyphPen(gs)
        gs[g].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyphs[g] = pen.glyph()
    f["loca"] = newTable("loca")
    f["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = glyphs
    del f["CFF "]
    if "VORG" in f:
        del f["VORG"]
    glyf.compile(f)
    hmtx = f["hmtx"]
    for g, gl in glyf.glyphs.items():
        if hasattr(gl, "xMin"):
            hmtx[g] = (hmtx[g][0], gl.xMin)
    f["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for k in ("maxZones",):
        setattr(maxp, k, 1)
    for k in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions"):
        setattr(maxp, k, 0)
    maxp.maxComponentElements = max(len(getattr(gl, "components", None) or [])
                                    for gl in glyf.glyphs.values())
    maxp.compile(f)
    post = f["post"]
    post.formatType = 2.0
    post.extraNames = []
    post.mapping = {}
    post.glyphOrder = order
    try:
        post.compile(f)
    except OverflowError:
        post.formatType = 3.0
    f["head"].glyphDataFormat = 0
    f.sfntVersion = bytes([0, 1, 0, 0]).decode("latin-1")  # TrueType outlines
    dst.parent.mkdir(parents=True, exist_ok=True)
    f.save(str(dst))


def _register_lm_sans() -> str | None:
    """Register Latin Modern Sans (regular, oblique, bold, bold oblique) from the TeX
    installation with matplotlib, converted once to TrueType (cached in matplotlib's cache
    directory); return its family name, or None if kpsewhich or the files are missing."""
    import shutil
    import subprocess

    import matplotlib
    from matplotlib import font_manager

    exe = shutil.which("kpsewhich")
    if exe is None:
        return None
    cache = Path(matplotlib.get_cachedir()) / "lmsans_ttf"
    found = None
    for f in ("lmsans10-regular.otf", "lmsans10-oblique.otf", "lmsans10-bold.otf",
              "lmsans10-boldoblique.otf"):
        p = subprocess.run([exe, f], capture_output=True, text=True).stdout.strip()
        if not (p and Path(p).is_file()):
            continue
        ttf = cache / (Path(f).stem + ".ttf")
        if not ttf.is_file():
            _otf_to_ttf(Path(p), ttf)
        font_manager.fontManager.addfont(str(ttf))
        found = "Latin Modern Sans"
    return found


def talk_rc() -> dict:
    fam = _register_lm_sans()
    if fam is None:
        import warnings

        warnings.warn("Latin Modern Sans not found (kpsewhich): talk figures fall back to DejaVu Sans")
    return {
        "font.family": "sans-serif", "font.sans-serif": [fam or "DejaVu Sans", "DejaVu Sans"],
        "mathtext.fontset": "cm", "axes.unicode_minus": True,
        "font.size": TALK_FS_LABEL, "axes.titlesize": TALK_FS_LABEL,
        "axes.labelsize": TALK_FS_LABEL, "figure.titlesize": TALK_FS_LABEL,
        "figure.labelsize": TALK_FS_LABEL, "xtick.labelsize": TALK_FS_TICK,
        "ytick.labelsize": TALK_FS_TICK, "legend.fontsize": TALK_FS_TICK,
        "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "figure.constrained_layout.h_pad": 1.5 / 72, "figure.constrained_layout.w_pad": 1.5 / 72,
        "figure.constrained_layout.hspace": 0.02, "figure.constrained_layout.wspace": 0.02,
        # Type 42 (TrueType): Latin Modern Sans is converted to TrueType above; the original
        # CFF-based OpenType would be embedded with a font-type mismatch
        "pdf.fonttype": 42, "savefig.dpi": 300,
    }


@contextmanager
def talk_style(plt):
    """Apply the talk rcParams (on top of whatever style the figure already uses)."""
    with plt.rc_context(talk_rc()):
        yield


def talk_figsize(name: str) -> tuple[float, float]:
    w, h = TALK_SLOTS[name]
    return w * TEX_PT, h * TEX_PT
