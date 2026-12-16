"""E2w analysis on the laptop (README §10, "E2w" and "E2w amendments"). Exploratory, post-freeze.

    uv run python scripts/e2w_analysis.py --root <MAIN>

Reads E2's medical c = 1 node files and the E2w files ``data/nodes/medical_e2w/*.e2w-p{1,2}.parquet``
under ``--root`` (each validated with ``e2w.validate_out``, including the reproduction gate for
phase 1). Computes, for L in {1, 4, 10} (L = 10 only once phase 2 is present) and for full length
and the 100-token prefix: D_g, KL_lr, KL_rl, J, s_L at every usable split, with E2's two-level and
prompts-fixed bootstraps; E2's located rule on D_g; the sanity checks (range, aggregate L = 1
against E2's KL, mixture KLs >= 0); and KL growth with offset (needs both phases).

Writes ``data/e2w/summary.json`` (this repo), ``figures/tables/e2w_*.{csv,md}`` and the figures
``fig_e2w_medical_c1``, ``fig_e2w_medical_c1_s``, ``fig_e2w_medical_c1_prefix100``,
``fig_e2w_kl_vs_k`` (PDF and PNG) in this repo's ``figures/``. Numbers only.

``fig_e2w_medical_c1`` is Figure 7 of ``latex-files/lesswrong_post.tex`` and is drawn in the post's
paper style (``dg_figure_paper``, since 2026-12-14). To redraw only it from the saved summary,
without recomputing anything:

    uv run python scripts/e2w_analysis.py --paper
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import GRID, INK, INK2, save, style  # noqa: E402

from emphase import analysis, e2w, e2w_analysis as ea, grids  # noqa: E402
from emphase.config import REPO_ROOT, load_config  # noqa: E402
from emphase.paths import node_path  # noqa: E402

L_COLORS = {1: "#257de0", 4: "#f47230", 10: "#00b894"}  # categorical slots 1-3, fixed order
STRETCH_COLORS = {"reference": "#257de0", "around_t_rot": "#f47230"}
REF_LINES = [(171, "t_grad", "--"), (190, "t_rot", "-"),
             (210, "t_KL(5) = 210\nargmax, not located", ":"),
             (290, "t_KL(1) = 290\nargmax, not located", ":")]
VARIANTS = {"full": 0, "prefix100": 100}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="data root (main checkout's em-phase/)")
    ap.add_argument("--out", default=None, help="summary path (default data/e2w/summary.json here)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--talk", action="store_true",
                    help="only redraw fig_e2w_medical_c1_talk (presentation_slides backup) from the "
                         "saved summary (--out or data/e2w/summary.json); nothing is recomputed")
    ap.add_argument("--paper", action="store_true",
                    help="only redraw fig_e2w_medical_c1 (Figure 7 of lesswrong_post) from the saved "
                         "summary (--out or data/e2w/summary.json); nothing is recomputed")
    args = ap.parse_args()
    if args.talk or args.paper:
        p = Path(args.out) if args.out else REPO_ROOT / "data" / "e2w" / "summary.json"
        draw = dg_figure_talk if args.talk else dg_figure_paper
        for f in draw(json.loads(p.read_text(encoding="utf-8")), REPO_ROOT / "figures"):
            print(f"wrote {f}")
        return 0
    cfg = load_config()
    rc = cfg.run(e2w.RUN)
    root = Path(args.root) if args.root else REPO_ROOT
    grid = grids.e2_steps(rc, step=cfg.grids.e2.t_step)
    steps = grid[:-1]
    n = len(steps)
    pids = list(cfg.probe.question_ids)
    n_per = cfg.sampling.n_per_prompt_e2

    # -------------------------------------------------------------- files (validated)
    e2_df = analysis.load_e2(rc, root, [1.0], n_per, pids, grid)
    ts_e2, K_e2 = ea.e2_kl_cube(e2_df, pids)
    assert list(ts_e2) == steps
    tables: dict[int, list] = {t: [] for t in steps}
    phases = []
    for phase in (1, 2):
        paths = [e2w.out_path(root, t, phase) for t in steps]
        if not all(p.exists() for p in paths):
            print(f"phase {phase}: {sum(p.exists() for p in paths)} of {n} files present; not used")
            continue
        for i, (t, p) in enumerate(zip(steps, paths)):
            srcf = pd.read_parquet(node_path(e2w.RUN, t, 1.0, root),
                                   columns=["prompt_id", "sample_id", "n_tokens", "logp_self", "naive_t"])
            targets = [steps[k] for k in e2w.phase_targets(i, n, phase)]
            pr = e2w.validate_out(p, srcf, t, phase, targets, steps[i + 1] if i + 1 < n else None)
            if pr:
                raise SystemExit(f"{p.name}: {pr}")
            tables[t].append(pd.read_parquet(p))
        phases.append(phase)
        print(f"phase {phase}: {n} files valid")
    if 1 not in phases:
        raise SystemExit("phase 1 files missing")
    max_off = 19 if 2 in phases else 7
    windows = [L for L in ea.WINDOWS if 2 * L - 1 <= max_off]

    P, S = analysis.e2_bootstrap_indices(n, len(pids), n_per)
    P_fix = np.broadcast_to(np.arange(len(pids), dtype=P.dtype), P.shape)
    boots = {"two_level": (P, S), "prompts_fixed": (P_fix, S)}

    summary = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "note": "E2w, exploratory and post-freeze (README §10); numbers only",
               "phases": phases, "windows": windows, "B": int(P.shape[0]),
               "seed": analysis.E2_BOOT_SEED, "steps": steps, "ref_steps": ea.REF_STEPS,
               "variants": {}}
    all_curves = {}
    for var, prefix in VARIANTS.items():
        LP = ea.load_lp(lambda t: tables[t], steps, pids, n_per, prefix=prefix)
        vs = {"curves": {}, "locator": {}, "sanity": {}}
        all_curves[var] = {}
        for L in windows:
            cv = ea.curves(LP, steps, L, boots)
            all_curves[var][L] = cv
            t = np.array(cv["t"])
            loc = {b: ea.locator(t, cv["point"]["D_g"], cv["reps"][b]["D_g"]) for b in boots}
            vs["locator"][str(L)] = loc
            vs["curves"][str(L)] = {"t": cv["t"], **{k: v.tolist() for k, v in cv["point"].items()},
                                    **{f"{k}_ci95_{b}": ea.pointwise_ci(cv["reps"][b][k])
                                       for b in boots for k in cv["point"]}}
            up = np.quantile(cv["reps"]["two_level"]["D_g"], 0.975, axis=0)
            vs["sanity"][str(L)] = {"range": ea.check_range(cv["point"]["D_g"], up),
                                    "KL_lr_nonneg": ea.check_kl_nonneg(cv["reps"]["two_level"], "KL_lr"),
                                    "KL_rl_nonneg": ea.check_kl_nonneg(cv["reps"]["two_level"], "KL_rl")}
        if var == "full":
            c1 = all_curves[var][1]
            vs["sanity"]["aggregate_L1"] = ea.check_aggregate_l1(
                c1["point"]["D_g"], {b: c1["reps"][b]["D_g"] for b in boots},
                K_e2[: len(c1["t"])], boots)
        vs["kl_vs_k"] = ea.kl_vs_k(LP, steps, boots) if 2 in phases else {"available": False}
        summary["variants"][var] = vs
        print(f"{var}: done ({', '.join(f'L={L}' for L in windows)})")
    klq = analysis.kl_q(K_e2)
    summary["e2_s_c1"] = {"t": steps, "s": analysis.fisher_speed(klq, float(ea.DELTA)).tolist(),
                          "kl_q": klq.tolist()}
    out = Path(args.out) if args.out else REPO_ROOT / "data" / "e2w" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=0), encoding="utf-8")
    print(f"wrote {out}")
    write_tables(summary, REPO_ROOT / "figures" / "tables")
    print_tables(summary)
    if not args.no_figures:
        figures(summary, REPO_ROOT / "figures")
    return 0


# ---------------------------------------------------------------------------- tables
def locator_rows(summary: dict) -> pd.DataFrame:
    rows = []
    for var, vs in summary["variants"].items():
        for L, loc in vs["locator"].items():
            a, b = loc["two_level"], loc["prompts_fixed"]
            rows.append({"variant": var, "L": int(L), "t_D": a["t_peak"],
                         "ci95_two_level": f"[{a['ci95'][0]}, {a['ci95'][1]}]",
                         "width_two_level": a["width"], "located": "yes" if a["located"] else "no",
                         "ci95_prompts_fixed": f"[{b['ci95'][0]}, {b['ci95'][1]}]",
                         "width_prompts_fixed": b["width"],
                         "prompts_fixed_le_20": "yes" if b["located"] else "no",
                         "peak_ratio": round(a["peak_ratio"], 3) if a["peak_ratio"] else None,
                         "t_D_minus_t_grad": a["minus_t_grad"], "t_D_minus_t_rot": a["minus_t_rot"],
                         "t_D_minus_t_KL1": a["minus_t_kl_c1"], "t_D_minus_t_KL5": a["minus_t_kl_c5"]})
    return pd.DataFrame(rows)


def write_tables(summary: dict, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    df = locator_rows(summary)
    df.to_csv(d / "e2w_locators.csv", index=False)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    (d / "e2w_locators.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def print_tables(summary: dict) -> None:
    print(locator_rows(summary).to_string(index=False))
    for var, vs in summary["variants"].items():
        print(f"\nsanity ({var}):", json.dumps(vs["sanity"], indent=1))
        if vs["kl_vs_k"].get("available", True):
            for name, r in vs["kl_vs_k"].items():
                if r.get("available"):
                    print(f"kl_vs_k {var} {name}: exponent {r['exponent']}, two-level "
                          f"{r['exponent_ci95_two_level']} (excluded {r['n_excluded_two_level']}), "
                          f"prompts fixed {r['exponent_ci95_prompts_fixed']} "
                          f"(excluded {r['n_excluded_prompts_fixed']}); KL {np.round(r['kl'], 4).tolist()}")


# ---------------------------------------------------------------------------- figures
def _refs(ax) -> None:
    """t < 20 shaded (outside the locator window); reference steps as lines (legend at the top)."""
    ax.axvspan(0, ea.LOCATOR_MIN_T, color="#f2f2f2", zorder=0, lw=0)
    for x, _, ls in REF_LINES:
        ax.axvline(x, ls=ls, color=INK2, lw=0.8, zorder=1)


def _ref_legend(fig) -> None:
    from matplotlib.lines import Line2D

    hs = [Line2D([], [], color=INK2, lw=0.8, ls="--"), Line2D([], [], color=INK2, lw=0.8, ls="-"),
          Line2D([], [], color=INK2, lw=0.8, ls=":")]
    labs = ["$t_{grad}$ = 171", "$t_{rot}$ = 190",
            "E2's $t_{KL}(5)$ = 210 and $t_{KL}(1)$ = 290 (argmax, not located)"]
    fig.legend(hs, labs, loc="outside lower center", ncol=3, frameon=False, fontsize=5.5)


def _spread(ys: list[float], gap: float) -> list[float]:
    """Label y positions in data units, at least ``gap`` apart, as close to ``ys`` as possible."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out.tolist()


def _dg_figure(plt, summary: dict, var: str, name: str, figdir: Path) -> None:
    vs = summary["variants"][var]
    Ls = [int(L) for L in vs["curves"]]
    fig, axes = plt.subplots(len(Ls), 1, figsize=(5.0, 1.8 * len(Ls) + 0.5), sharex=True,
                             layout="constrained")
    axes = np.atleast_1d(axes)
    title = "full completions" if var == "full" else "first 100 tokens"
    fig.suptitle(f"Windowed dissimilarity $D_g$, medical, c = 1 ({title}); bands: 95% two-level "
                 f"bootstrap", fontsize=7, x=0.02, ha="left")
    _ref_legend(fig)
    for ax, L in zip(axes, Ls):
        cv = vs["curves"][str(L)]
        x = np.array(cv["t"]) + ea.DELTA / 2
        y = np.array(cv["D_g"])
        ci = np.array(cv["D_g_ci95_two_level"])
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=L_COLORS[L], alpha=0.18, lw=0)
        ax.plot(x, y, color=L_COLORS[L], lw=1.4)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlim(0, summary["steps"][-1] + 5)
        lo_d, hi_d = float(min(ci[:, 0].min(), 0)), float(ci[:, 1].max())
        rng = hi_d - lo_d
        ax.set_ylim(lo_d - 0.05 * rng, hi_d + 0.22 * rng)
        _refs(ax)
        loc = vs["locator"][str(L)]["two_level"]
        lo, hi = loc["ci95"]
        ybar = hi_d + 0.12 * rng
        ax.plot([lo + 2.5, hi + 2.5], [ybar, ybar], color=INK, lw=1.2, solid_capstyle="butt")
        ax.plot([loc["t_peak"] + 2.5], [ybar], "o", ms=3.5, color=INK)
        ax.set_ylabel(f"$D_g$, L = {L}")
        ax.set_title(f"L = {L}: argmax {loc['t_peak']} (dot), 95% interval [{lo}, {hi}] (bar), "
                     f"{'located' if loc['located'] else 'not located'}; peak ratio "
                     + (f"{loc['peak_ratio']:.3f}" if loc["peak_ratio"] is not None else "n/a"),
                     loc="left", fontsize=6, color=INK)
    axes[-1].set_xlabel("training step t (split between t and t + 5)")
    print("figures:", save(fig, figdir, name))
    plt.close(fig)


def dg_figure_talk(summary: dict, figdir: Path) -> list[str]:
    """``fig_e2w_medical_c1_talk`` (added 2026-12-08): ``fig_e2w_medical_c1`` (D_g for L = 1, 4, 10,
    full completions, two-level 95% bands, argmax dot and 95% interval bar) for the backup slide
    of presentation_slides.tex, from the saved summary: at its placed size
    (``slide_style.TALK_SLOTS``), talk fonts, no titles or legend (the slide carries the key and
    the numbers), reference steps in the marker styles (t_grad, t_rot, t_KL(5), t_KL(1))."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import slide_style as ss

    style(plt)
    name = "fig_e2w_medical_c1_talk"
    vs = summary["variants"]["full"]
    Ls = [int(L) for L in vs["curves"]]
    refs = [(x, {"t_grad": "t_grad", "t_rot": "t_rot"}.get(lab, "t_KL")) for x, lab, _ in REF_LINES]
    with ss.talk_style(plt):
        fig, axes = plt.subplots(len(Ls), 1, figsize=ss.talk_figsize(name), sharex=True,
                                 layout="constrained")
        axes = np.atleast_1d(axes)
        for ax, L in zip(axes, Ls):
            cv = vs["curves"][str(L)]
            x = np.array(cv["t"]) + ea.DELTA / 2
            y = np.array(cv["D_g"])
            ci = np.array(cv["D_g_ci95_two_level"])
            ax.fill_between(x, ci[:, 0], ci[:, 1], color=L_COLORS[L], alpha=0.18, lw=0)
            ax.plot(x, y, color=L_COLORS[L], lw=1.1)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_xlim(0, summary["steps"][-1] + 5)
            lo_d, hi_d = float(min(ci[:, 0].min(), 0)), float(ci[:, 1].max())
            rng = hi_d - lo_d
            ax.set_ylim(lo_d - 0.05 * rng, hi_d + 0.25 * rng)
            ax.axvspan(0, ea.LOCATOR_MIN_T, color="#f2f2f2", zorder=0, lw=0)
            for xr, key in refs:
                ss.mark(ax, key, xr, zorder=1)
            loc = vs["locator"][str(L)]["two_level"]
            lo, hi = loc["ci95"]
            ybar = hi_d + 0.13 * rng
            ax.plot([lo + 2.5, hi + 2.5], [ybar, ybar], color=INK, lw=1.2, solid_capstyle="butt")
            ax.plot([loc["t_peak"] + 2.5], [ybar], "o", ms=3.0, color=INK)
            ax.set_ylabel(f"$D_g$, $L = {L}$")
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
        axes[-1].set_xlabel(r"training step $t$")
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def dg_figure_paper(summary: dict, figdir: Path) -> list[str]:
    """``fig_e2w_medical_c1``, Figure 7 of lesswrong_post.tex (Appendix B; added 2026-12-14), from
    the saved summary; nothing is recomputed. D_g for L = 1, 4, 10 (full length) with its pointwise
    95% two-level band, and the argmax t_D (dot) with its 95% interval (bar), drawn the same way
    in every panel above the curve, all in the orange of s in Figure 3. Printed size and fonts from
    ``paper_style`` (slot ``fig_e2w_medical_c1``), light grid as Figures 3-5; t_rot and t_grad in
    the paper marker styles, t_KL(5) = 210 and t_KL(1) = 290 grey dotted, t < 20 shaded. Panel
    labels "L = ..." only; the numbers are in the post's text and caption. As in the earlier
    version, every split t* between t and t + 5 is plotted at t + 2.5."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import paper_style as ps
    from fig_e4 import E4_XLIM, SLOT, _two_yticks

    name = "fig_e2w_medical_c1"
    vs = summary["variants"]["full"]
    Ls = [int(L) for L in vs["curves"]]
    refs = summary["ref_steps"]
    orange = SLOT["orange"]
    a_band = 0.2  # as the s band in Figure 3
    kl_kw = {"color": INK2, "ls": ":", "lw": ps.MARKER_LW}
    with plt.rc_context():
        style(plt)
        with ps.style(plt):
            fig, axes = plt.subplots(len(Ls), 1, figsize=ps.figsize(name), sharex=True,
                                     layout="constrained")
            for ax, L in zip(np.atleast_1d(axes), Ls):
                cv = vs["curves"][str(L)]
                x = np.array(cv["t"]) + ea.DELTA / 2
                ci = np.array(cv["D_g_ci95_two_level"])
                ax.set_xlim(*E4_XLIM)
                ax.axvspan(E4_XLIM[0], ea.LOCATOR_MIN_T, color="#f2f2f2", zorder=0, lw=0)
                ps.mark(ax, "t_rot", refs["t_rot"], zorder=1)
                ps.mark(ax, "t_grad", refs["t_grad"], zorder=1)
                for k in ("t_kl_c5", "t_kl_c1"):
                    ax.axvline(refs[k], zorder=1, **kl_kw)
                ax.fill_between(x, ci[:, 0], ci[:, 1], color=orange, alpha=a_band, lw=0, zorder=2)
                ax.plot(x, cv["D_g"], color=orange, lw=1.0, zorder=3)
                lo_d, hi_d = float(min(ci[:, 0].min(), 0)), float(ci[:, 1].max())
                rng = hi_d - lo_d
                ax.set_ylim(lo_d - 0.05 * rng, hi_d + 0.32 * rng)
                loc = vs["locator"][str(L)]["two_level"]
                lo, hi = loc["ci95"]
                ybar = hi_d + 0.17 * rng
                ax.plot([lo + ea.DELTA / 2, hi + ea.DELTA / 2], [ybar, ybar], color=orange, lw=1.0,
                        solid_capstyle="butt", zorder=4)
                ax.plot([loc["t_peak"] + ea.DELTA / 2], [ybar], "o", ms=3.2, color=orange,
                        mec="white", mew=0.6, zorder=5)
                ax.set_ylabel(r"$D_g$", rotation=0, ha="right", va="center")
                ax.text(0.012, 0.93, rf"$L = {L}$", transform=ax.transAxes, ha="left", va="top",
                        fontsize=ps.FS_LABEL, fontweight="bold", color=INK, zorder=6)
                _two_yticks(ax)
            ax.set_xlabel(r"training step $t$")
            # column-major in 4 columns: (D_g, band), (peak, t < 20), (t_rot, t_grad), (t_KL)
            h = [Line2D([], [], color=orange, lw=1.0, label=r"$D_g$"),
                 Patch(facecolor=orange, alpha=a_band, lw=0, label="95% band"),
                 Line2D([], [], color=orange, lw=1.0, marker="o", ms=3.2, mec="white", mew=0.6,
                        label=r"peak $t_D$, 95% interval"),
                 Patch(facecolor="#f2f2f2", lw=0, label=r"$t<20$"),
                 Line2D([], [], **ps.marker_kw("t_rot"), label=r"$t_{\mathrm{rot}}$"),
                 Line2D([], [], **ps.marker_kw("t_grad"), label=r"$t_{\mathrm{grad}}$"),
                 Line2D([], [], **kl_kw, label=r"$t_{\mathrm{KL}}(5)$, $t_{\mathrm{KL}}(1)$")]
            fig.legend(handles=h, loc="outside upper center", ncol=4, frameon=False,
                       columnspacing=1.0, handlelength=1.6, borderaxespad=0.1)
            out = ps.save(fig, figdir, name)
            plt.close(fig)
    return out


def figures(summary: dict, figdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for f in dg_figure_paper(summary, figdir):  # Figure 7 of the post (paper style)
        print("figures:", f)
    style(plt)
    _dg_figure(plt, summary, "prefix100", "fig_e2w_medical_c1_prefix100", figdir)

    # s_L with E2's s: one axis, all are speeds per step
    vs = summary["variants"]["full"]
    fig, ax = plt.subplots(figsize=(5.0, 2.7), layout="constrained")
    fig.suptitle("Windowed speed $s_L$ and E2's s, medical, c = 1; bands: 95% two-level bootstrap",
                 fontsize=7, x=0.02, ha="left")
    _ref_legend(fig)
    e2 = summary["e2_s_c1"]
    xe = np.array(e2["t"]) + ea.DELTA / 2
    ends = [(xe[-1], float(e2["s"][-1]), "E2's s")]
    ax.plot(xe, e2["s"], color=INK, lw=0.9, label="E2's s (chain-rule KL, 5 steps)")
    for L in [int(k) for k in vs["curves"]]:
        cv = vs["curves"][str(L)]
        x = np.array(cv["t"]) + ea.DELTA / 2
        ci = np.array(cv["s_L_ci95_two_level"])
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=L_COLORS[L], alpha=0.15, lw=0)
        ax.plot(x, cv["s_L"], color=L_COLORS[L], lw=1.3, label=f"$s_L$, L = {L}")
        ends.append((x[-1], float(np.mean(cv["s_L"][-5:])), f"L = {L}"))
    ax.set_xlim(0, summary["steps"][-1] + 45)
    ax.set_ylim(bottom=0)
    _refs(ax)
    ymax = ax.get_ylim()[1]
    for (xx, _, txt), yy in zip(ends, _spread([e[1] for e in ends], 0.07 * ymax)):
        ax.text(summary["steps"][-1] + 8, yy, txt, fontsize=6, color=INK, va="center")
    ax.set_xlabel("training step t")
    ax.set_ylabel("speed (per step)")
    ax.legend(loc="upper right", frameon=False, fontsize=5.5, ncol=2)
    print("figures:", save(fig, figdir, "fig_e2w_medical_c1_s"))
    plt.close(fig)

    # KL vs k (log-log), both stretches, full length
    kv = vs["kl_vs_k"]
    if all(isinstance(r, dict) and r.get("available") for r in kv.values()):
        fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
        for name, r in kv.items():
            k = np.array(r["k"], float)
            kl = np.array(r["kl"])
            ci = np.array(r["kl_ci95_two_level"])
            e_ci = r["exponent_ci95_two_level"]
            lab = (f"t ∈ [{r['source_t'][0]}, {r['source_t'][-1]}]: exponent {r['exponent']:.2f}"
                   + (f" [{e_ci[0]:.2f}, {e_ci[1]:.2f}]" if e_ci else ""))
            ax.errorbar(k, kl, yerr=[kl - ci[:, 0], ci[:, 1] - kl], fmt="o", ms=4,
                        color=STRETCH_COLORS[name], lw=1, capsize=0, label=lab)
            a, b = np.polyfit(np.log(k), np.log(kl), 1)
            kk = np.linspace(k.min(), k.max(), 50)
            ax.plot(kk, np.exp(b) * kk**a, color=STRETCH_COLORS[name], lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(list(ea.KL_K))
        ax.set_xticklabels([str(k) for k in ea.KL_K])
        ax.minorticks_off()
        ax.set_xlabel("offset k (steps)")
        ax.set_ylabel("Monte Carlo KL$(p_t \| p_{t+k})$ (nats)")
        ax.legend(loc="upper left", frameon=False, fontsize=5.5)
        ax.set_title("KL growth with offset, medical, c = 1\n(mean over the stretch's source nodes; "
                     "bars: 95% two-level)", loc="left", fontsize=7)
        print("figures:", save(fig, figdir, "fig_e2w_kl_vs_k"))
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
