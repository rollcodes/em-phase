"""Render every PDF in ``figures/`` to a PNG next to it (first page, 200 dpi), with PyMuPDF.

    uv run python scripts/figures_to_png.py [--dpi 200] [--figdir figures]

The notebook (``notebooks/results.ipynb``) shows figures as PNGs. Converting the existing PDFs
means the E0 and E2 figure scripts need not be rerun, so their numbers cannot change. A PNG is
rewritten from its PDF; nothing else is touched. Needs the dev dependency ``pymupdf``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from emphase.config import REPO_ROOT


def convert(figdir: Path, dpi: int = 200) -> list[tuple[str, int, int]]:
    import fitz  # PyMuPDF

    out = []
    for pdf in sorted(figdir.glob("*.pdf")):
        with fitz.open(pdf) as doc:
            pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
            png = pdf.with_suffix(".png")
            pix.save(png)
            out.append((png.name, pix.width, pix.height))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figdir", default=str(REPO_ROOT / "figures"))
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    done = convert(Path(args.figdir), args.dpi)
    for name, w, h in done:
        print(f"wrote {name} ({w} x {h} px)")
    print(f"{len(done)} PDFs converted at {args.dpi} dpi")


if __name__ == "__main__":
    main()
