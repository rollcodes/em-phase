"""Make the report figures into ``figures/`` (PDF + PNG) and their summaries.

    uv run python scripts/make_figures.py e2                 # every run whose E2 nodes are complete
    uv run python scripts/make_figures.py e2 --runs medical
    uv run python scripts/make_figures.py e2 --root <dir> --max-t 10 --n-per-prompt 1   # plumbing

e2 writes ``data/e2/summary.json`` and
- ``fig_e2_{run}`` (Fig. 2): s(t, c) per c with its pointwise 95% bootstrap band at edge
  midpoints; t_rot solid, t_grad dashed, epoch boundaries dotted, t < 20 shaded. The y-axis
  fits the data; the bf16 bias values go in the caption (``figures/fig_e2_captions.md``);
- ``fig_e2_{run}_diag``: s(t, c) again, now with the A100 precision test's bf16 bias as a thin
  line in units of s, sqrt(2|bias|)/5 (mean |bias| over that c's three test edges; the test ran
  on medical only, so the line is drawn for medical only), then per-token KL, mean completion
  length, truncation rate, mean per-token entropy (stacked panels, same markers; truncation has
  its own panel instead of a second axis);
- ``fig_e2_all``: s(t, 5) / median_{t >= 20} s(t, 5) against t - t_rot for every run with data.
  ``e2 --slide`` writes only its slide version ``fig_e2_all_slide`` from the existing summary.
Numbers are computed by ``emphase.analysis`` (README §5, Amendments 2026-11-25); nothing here
interprets them.

e4 (README §5 and its Amendments 2026-11-29; ``analysis.e4_analysis``) reads every E4 node
(``e4.read_e4_node``), the judge outputs (``order.load_judge_dists``) and E2's medical nodes,
writes ``data/e4/summary.json`` and the figures listed in ``scripts/fig_e4.py``, and prints
the verdicts and counts. Exit code 3 if Proposition 4 is violated on any edge (a bug, not a
finding). e0/e5: later tasks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from emphase import analysis, grids
from emphase.config import REPO_ROOT, load_config

COLORS = {1.0: "#257de0", 5.0: "#f47230"}  # categorical slots 1, 2 (dataviz default palette)
RUN_COLORS = {"medical": "#257de0", "finance": "#f47230", "sports": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(plt) -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.4, "savefig.dpi": 200,
        "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
    })


def markers(ax, info: dict, label: bool = True) -> None:
    """t < 20 shaded, t_rot solid, t_grad dashed, epoch boundaries dotted."""
    ax.axvspan(ax.get_xlim()[0], analysis.E2_LOCATOR_MIN_T, color="#f2f2f2", zorder=0, lw=0)
    kw = dict(color=INK2, lw=0.9, zorder=1)
    if info.get("t_rot") is not None:
        ax.axvline(info["t_rot"], ls="-", **kw)
    if info.get("t_grad") is not None:
        ax.axvline(info["t_grad"], ls="--", **kw)
    for tb in info.get("epoch_boundaries", []):
        ax.axvline(tb, ls=":", **kw)
    if label:
        y = ax.get_ylim()[1]
        for x, txt in ((info.get("t_rot"), "t_rot"), (info.get("t_grad"), "t_grad")):
            if x is not None:
                ax.text(x, y, f" {txt}", fontsize=6, color=INK2, va="top",
                        ha="left" if txt == "t_rot" else "right")


def save(fig, figdir: Path, name: str) -> list[str]:
    figdir.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        p = figdir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out.append(str(p))
    return out


def fig2(plt, run: str, curves: dict, info: dict, figdir: Path) -> list[str]:
    cs = sorted(curves)
    fig, axes = plt.subplots(len(cs), 1, figsize=(3.6, 1.9 * len(cs)), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cs):
        cu = curves[c]
        t, dt = np.array(cu["t"]), np.array(cu["dt"])
        x = t + dt / 2
        lo, hi = np.array(cu["s_ci95"]).T
        ax.fill_between(x, lo, hi, color=COLORS.get(c, INK2), alpha=0.25, lw=0)
        ax.plot(x, cu["s"], color=COLORS.get(c, INK2), lw=1.4)
        if cu["t_kl"] is not None:
            i = cu["t"].index(cu["t_kl"])
            ax.plot([x[i]], [cu["s"][i]], "o", ms=4, color=COLORS.get(c, INK2), mec="white", mew=0.8)
        ax.set_xlim(0, x.max() + 5)
        ax.set_ylim(bottom=0)
        markers(ax, info)
        ax.set_ylabel(f"s(t, c={c:g})")
        loc = (f"t_KL = {cu['t_kl']} (95% {cu['t_kl_ci95'][0]}–{cu['t_kl_ci95'][1]})"
               if cu["t_kl"] is not None else "no edge with t ≥ 20")
        ax.set_title(f"{run}, c = {c:g}: {loc}", loc="left")
    axes[-1].set_xlabel("training step t (edge midpoint)")
    out = save(fig, figdir, f"fig_e2_{run}")
    plt.close(fig)
    return out


def fig_diag(plt, run: str, curves: dict, info: dict, figdir: Path) -> list[str]:
    panels = [("s", "s(t, c), bf16 bias"), ("kl_per_token", "KL per token"),
              ("mean_len", "mean length (tokens)"), ("trunc_rate", "truncation rate"),
              ("entropy_per_token", "entropy per token")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(3.6, 7.0), sharex=True,
                             constrained_layout=True)
    for ax, (key, lab) in zip(axes, panels):
        ends = []
        for c in sorted(curves):
            cu = curves[c]
            x = np.array(cu["t"]) + np.array(cu["dt"]) / 2
            ax.plot(x, cu[key], color=COLORS.get(c, INK2), lw=1.2, label=f"c = {c:g}")
            ends.append((cu[key][-1], c, x[-1]))
        ax.set_xlim(0, x.max() + 18)
        ax.set_ylim(bottom=0)
        biases = info.get("bf16_bias_s_units") or {}
        if key == "s" and biases:
            for c in sorted(curves):
                b = biases.get(f"{c:g}")
                if b is None:
                    continue
                ax.set_ylim(0, max(ax.get_ylim()[1], 1.15 * b))
                ax.axhline(b, color=COLORS.get(c, INK2), lw=0.6, ls="-.")
                ax.text(2, b, f"bf16 bias c={c:g}: {b:.3f}", fontsize=6, color=INK,
                        ha="left", va="bottom" if c == max(curves) else "top")
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        if len(ends) < 2 or abs(ends[0][0] - ends[1][0]) > 0.08 * span:  # skip colliding labels
            for y, c, xe in ends:
                ax.text(xe + 3, y, f"c={c:g}", fontsize=6, color=INK, va="center")
        markers(ax, info, label=(key == panels[0][0]))
        ax.set_ylabel(lab if key != "s" or biases else "s(t, c)")
    if len(curves) >= 2:  # in the KL-per-token panel, clear of the bias lines in the top one
        axes[1].legend(loc="upper right", frameon=False, ncol=2)
    axes[0].set_title(f"{run}: E2 diagnostics (not locators)", loc="left")
    axes[-1].set_xlabel("training step t (edge midpoint)")
    out = save(fig, figdir, f"fig_e2_{run}_diag")
    plt.close(fig)
    return out


def fig_all(plt, summary: dict, figdir: Path, c: float = 5.0) -> list[str]:
    fig, ax = plt.subplots(figsize=(3.6, 2.2), constrained_layout=True)
    n = 0
    for run, rs in summary["runs"].items():
        cu = rs["curves"].get(f"{c:g}")
        if cu is None or rs.get("t_rot") is None or not cu.get("median_s_t_ge_20"):
            continue
        x = np.array(cu["t"]) + np.array(cu["dt"]) / 2 - rs["t_rot"]
        ax.plot(x, np.array(cu["s"]) / cu["median_s_t_ge_20"], color=RUN_COLORS.get(run, INK2),
                lw=1.2, label=run)
        n += 1
    ax.axvline(0, color=INK2, lw=0.9)
    ax.axhline(1, color=INK2, lw=0.6, ls=":")
    ax.set_xlabel("t − t_rot (edge midpoint)")
    ax.set_ylabel(f"s(t, {c:g}) / median s (t ≥ 20)")
    if n >= 2:
        ax.legend(frameon=False)
    elif n == 1:
        ax.set_title(f"{next(iter(summary['runs']))}, c = {c:g}", loc="left")
    out = save(fig, figdir, "fig_e2_all")
    plt.close(fig)
    return out


def fig_all_slide(plt, summary: dict, figdir: Path, c: float = 5.0) -> list[str]:
    """``fig_e2_all_slide`` (added 2026-12-06): ``fig_e2_all`` for the E2 slide, drawn at its size
    there (``slide_style.SLOTS``, included at scale 1) with mathtext labels and the shared slide
    rcParams. Written only by ``make_figures.py e2 --slide``."""
    import slide_style as ss

    name = "fig_e2_all_slide"
    with ss.style(plt):
        fig, ax = plt.subplots(figsize=ss.figsize(name), layout="constrained")
        for run, rs in summary["runs"].items():
            cu = rs["curves"].get(f"{c:g}")
            if cu is None or rs.get("t_rot") is None or not cu.get("median_s_t_ge_20"):
                continue
            x = np.array(cu["t"]) + np.array(cu["dt"]) / 2 - rs["t_rot"]
            ax.plot(x, np.array(cu["s"]) / cu["median_s_t_ge_20"],
                    color=RUN_COLORS.get(run, INK2), lw=1.2, label=run)
        ax.axvline(0, color=INK2, lw=0.9)
        ax.axhline(1, color=INK2, lw=0.6, ls=":")
        ax.set_xlabel(r"$t - t_{\mathrm{rot}}$ (edge midpoint)")
        ax.set_ylabel(rf"$s(t,{c:g})\,/\,$median $s$ ($t \geq 20$)")
        ax.legend(frameon=False)
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def fig_all_talk(plt, summary: dict, figdir: Path, c: float = 5.0) -> list[str]:
    """``fig_e2_all_talk`` (added 2026-12-08): ``fig_e2_all_slide`` for presentation_slides.tex,
    at its placed size (``slide_style.TALK_SLOTS``), talk fonts, t_rot (at 0) in its marker
    style. Written only by ``make_figures.py e2 --talk``."""
    import slide_style as ss

    name = "fig_e2_all_talk"
    with ss.talk_style(plt):
        fig, ax = plt.subplots(figsize=ss.talk_figsize(name), layout="constrained")
        for run, rs in summary["runs"].items():
            cu = rs["curves"].get(f"{c:g}")
            if cu is None or rs.get("t_rot") is None or not cu.get("median_s_t_ge_20"):
                continue
            x = np.array(cu["t"]) + np.array(cu["dt"]) / 2 - rs["t_rot"]
            ax.plot(x, np.array(cu["s"]) / cu["median_s_t_ge_20"],
                    color=RUN_COLORS.get(run, INK2), lw=1.2, label=run)
        ss.mark(ax, "t_rot", 0, zorder=1)
        ax.axhline(1, color="#666666", lw=0.6, ls=":")
        ax.set_xlabel(r"$t - t_{\mathrm{rot}}$ (edge midpoint)")
        ax.set_ylabel(rf"$s(t,{c:g})\,/\,$median $s$ ($t \geq 20$)")
        ax.legend(frameon=False)
        out = ss.save(fig, figdir, name)
        plt.close(fig)
    return out


def write_captions(summary: dict, figdir: Path) -> str:
    """Captions for Fig. 2 per run; they carry the bf16 bias values the figure leaves out."""
    lines = ["# E2 figure captions", ""]
    med_bias = (summary["runs"].get("medical") or {}).get("bf16_bias_s_units")
    for run, rs in summary["runs"].items():
        cs = ", ".join(rs["curves"])
        lines.append(f"**fig_e2_{run}.** s(t, c) = sqrt(2 KL_Q)/dt for {run} at c = {cs}, at edge "
                     f"midpoints, with the pointwise 95% two-level bootstrap band (B = "
                     f"{summary['B']}, seed {summary['seed']}); dot: t_KL. Solid line t_rot = "
                     f"{rs['t_rot']}, dashed t_grad = {rs['t_grad']}, dotted epoch boundaries; "
                     "t < 20 (outside the locator window) shaded. Scored in strict fp32.")
        b = rs.get("bf16_bias_s_units") or med_bias
        if b:
            vals = ", ".join(f"c = {k}: {v:.3f}" for k, v in b.items())
            src = "" if rs.get("bf16_bias_s_units") else " (measured on medical; no test on this run)"
            lines.append(f"bf16 scoring bias from the A100 precision test, in units of s "
                         f"(sqrt(2 |bias|)/5, mean over three test edges per c){src}: {vals}. "
                         + (f"It is drawn in fig_e2_{run}_diag, not in this figure."
                          if rs.get("bf16_bias_s_units") else
                          "It is drawn only in fig_e2_medical_diag."))
        lines.append("")
    p = figdir / "fig_e2_captions.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return str(p)


def bf16_bias(report: Path) -> dict | None:
    if not report.is_file():
        return None
    edges = (json.loads(report.read_text(encoding="utf-8")).get("precision") or {}).get("edges")
    if not edges:
        return None
    out = {}
    for c in sorted({e["c"] for e in edges}):
        b = float(np.mean([abs(e["bias_bf16"]) for e in edges if e["c"] == c]))
        out[f"{c:g}"] = math.sqrt(2 * b) / 5
    return out


def run_e2(args, cfg) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    root = Path(args.root) if args.root else REPO_ROOT
    e0 = json.loads((REPO_ROOT / "data" / "e0" / "summary.json").read_text(encoding="utf-8"))
    pids = list(cfg.probe.question_ids)
    n_per = args.n_per_prompt or cfg.sampling.n_per_prompt_e2
    grid_cs = [float(c) for c in cfg.grids.e2.c]
    runs = args.runs or list(cfg.runs)
    summary = {"definition": "README §5, Amendments 2026-11-25", "B": analysis.E2_BOOT_B,
               "seed": analysis.E2_BOOT_SEED, "runs": {}}
    figs = []
    for name in runs:
        rc = cfg.run(name)
        steps = grids.e2_steps(rc, step=cfg.grids.e2.t_step)
        if args.max_t is not None:
            steps = [t for t in steps if t <= args.max_t]
        node_dir = root / "data" / "nodes" / name
        if not args.runs and not node_dir.is_dir():
            print(f"{name}: no node directory, skipped")
            continue
        # The c values a run was sampled at (README §7a block plan: finance and sports at c = 5
        # only): every grid c with at least one node file; load_e2 then requires all its nodes.
        from emphase.paths import node_path
        cs = [c for c in grid_cs if any(node_path(name, t, c, root).exists() for t in steps)]
        if not cs:
            print(f"{name}: no E2 node files, skipped")
            continue
        try:
            df = analysis.load_e2(rc, root, cs, n_per, pids, steps)
        except ValueError as e:
            if args.runs:
                raise
            print(f"{name}: E2 data incomplete, skipped ({str(e)[:160]})")
            continue
        info = {"t_rot": rc.t_rot, "t_grad": e0.get(name, {}).get("t_grad"),
                "epoch_boundaries": [b for b in e0.get(name, {}).get("epoch_boundaries", [])
                                     if b <= steps[-1]]}
        if name == "medical":
            info["bf16_bias_s_units"] = bf16_bias(REPO_ROOT / "logs" / "pod_a100" / "smoke_14b_report.json")
        curves = {}
        for c in cs:
            curves[c] = analysis.e2_curve(df, c, pids, info["t_rot"], info["t_grad"])
        summary["runs"][name] = {**info, "score_dtype": sorted(df["score_dtype"].unique().tolist()),
                                 "n_nodes": int(df.groupby(["t", "c"]).ngroups),
                                 "curves": {f"{c:g}": cu for c, cu in curves.items()}}
        figs += fig2(plt, name, curves, info, Path(args.figdir))
        figs += fig_diag(plt, name, curves, info, Path(args.figdir))
        for c, cu in curves.items():
            keys = ("t_kl", "t_kl_ci95", "t_kl_ci_width", "located", "peak_ratio",
                    "t_kl_minus_t_rot", "t_kl_minus_t_grad", "share_within_5_of_t_rot")
            print(f"{name} c={c:g}: " + ", ".join(f"{k}={cu[k]}" for k in keys))
    if summary["runs"]:
        figs += fig_all(plt, summary, Path(args.figdir))
        figs.append(write_captions(summary, Path(args.figdir)))
    out = Path(args.summary) if args.summary else REPO_ROOT / "data" / "e2" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    for f in figs:
        print(f"wrote {f}")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _nan_to_none(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan_to_none(v) for v in x]
    return x


def e4_report(s: dict) -> list[str]:
    """The numbers to report (no interpretation)."""
    r = s["refusals"]
    lines = [f"refusals: {r['n_refusal']} of {r['n_samples']} samples ({r['rate']:.4f}); "
             f"aligned {r['n_refusal_aligned']}, coherent {r['n_refusal_coherent']}; "
             f"truncation rate {s['trunc_rate']:.4f}"]
    nd = s["nodes"]
    for m in ("aligned", "coherent"):
        rates = [(t, c, k / n) for t, c, k, n in zip(nd["t"], nd["c"], nd[f"n_refusal_{m}"],
                                                    nd["n_samples"])]
        hi = [(t, c, round(r, 4)) for t, c, r in rates if r > 0.05]
        lines.append(f"refusal rate per node, {m}: max {max(r for *_, r in rates):.4f}; "
                     f"nodes above 5%: {hi if hi else 'none'}")
    if "judge" in s:
        lines.append(f"judge: {s['judge']}")
    if s.get("not_judged"):
        lines.append(f"not judged ({len(s['not_judged'])} nodes): {s['not_judged']}")
    for name, res in s["phi"].items():
        lines.append(f"phi_{name.upper()}:")
        for c, cu in res["curves"].items():
            h1 = res["h1"][c]
            lines.append(f"  c={c:>2}: t_O={cu['t_O']} ci95={cu['t_O_ci95']} width="
                         f"{cu['t_O_ci_width']} located={cu['located']} fit_failed="
                         f"{cu['n_boot_fit_failed']} ({cu['boot_fit_fail_share']:.3f}) at_bound="
                         f"{cu['t_O_at_bound']}; H1={h1['passed']}; H2={cu['h2']['passed']}; "
                         f"Prop4 t-edges ok={cu['prop4_all_ok']}")
        for c, j in res["joint"].items():
            lines.append(f"  joint c={c}: " + ", ".join(
                f"{k}={j.get(k)}" for k in ("t_kl", "t_O", "D_KL", "D_KL_ci95", "D_rot", "D_rot_ci95",
                                            "share_abs_D_KL_lt_abs_D_rot", "D_grad", "D_grad_ci95")))
        lines.append(f"  H3={res['h3']['passed']} {res['h3']}")
        p4 = res["prop4"]
        lines.append(f"  Prop. 4: all_ok={p4['all_ok']} ({p4['n_t_edges']} t-edges, "
                     f"{p4['n_c_edges']} c-edges); violations t {p4['t_edge_violations']} "
                     f"c {p4['c_edge_violations']}")
        if res.get("per_prompt"):
            for p, v in res["per_prompt"]["prompts"].items():
                lines.append(f"  prompt {p}: t_O,x={v['t_O_x']} t_KL,x={v['t_KL_x']} "
                             f"diff={v['diff']} step={v['step']}")
    return lines


def run_e4(args, cfg) -> int:
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from emphase import e4, order

    style(plt)
    root = Path(args.root) if args.root else REPO_ROOT
    run = "medical"
    rc = cfg.run(run)
    pids = list(cfg.probe.question_ids)
    nodes = e4.run_nodes(cfg, run)
    all_cs = sorted({float(n.c) for n in nodes})
    if args.cs:
        nodes = [n for n in nodes if float(n.c) in {float(c) for c in args.cs}]
    shape = e4.default_shape(cfg, pids)
    samples = pd.concat([e4.read_e4_node(n, root, shape).drop(
        columns=["prompt_ids", "completion_ids"], errors="ignore") for n in nodes],
        ignore_index=True)
    judged, judge_settings = order.load_judge_dists(Path(args.judge_root) if args.judge_root
                                                    else root / "data" / "judge", run)
    # Judge files also hold rows of nodes outside this E4 selection (E3 calibration rows at E2
    # nodes off the E4 grid; other c with --cs): they are not E4 samples here and are set aside,
    # counted. Within the selected nodes the join is exact (order.sample_table).
    grid = {(int(n.t), float(n.c)) for n in nodes}
    sel = pd.Series([(int(t), float(c)) in grid for t, c in zip(judged["t"], judged["c"])],
                    index=judged.index)
    judge_settings = {**judge_settings, "rows_outside_selection": int((~sel).sum()),
                      "completions_used": int(sel.sum())}
    judged = judged[sel]
    not_judged = []
    if args.judged_only:  # the plan's fallback: analyse the c values judged in full
        have = judged.groupby(["t", "c"]).size()
        n_per = len(pids) * shape.n_e4
        full = {k for k, v in have.items() if v == n_per}
        keep_cs = [c for c in sorted({float(n.c) for n in nodes})
                   if all((int(n.t), float(n.c)) in full for n in nodes if float(n.c) == c)]
        not_judged = [{"t": int(n.t), "c": float(n.c),
                       "judged_completions": int(have.get((int(n.t), float(n.c)), 0))}
                      for n in nodes if float(n.c) not in keep_cs]
        samples = samples[samples["c"].isin(keep_cs)]
        judged = judged[judged["c"].isin(keep_cs)]
        print(f"judged in full: c = {keep_cs}; not analysed: {len(not_judged)} nodes")
    table = order.sample_table(samples, judged)
    steps = grids.e2_steps(rc, step=cfg.grids.e2.t_step)
    e2_df = analysis.load_e2(rc, root, [1.0, 5.0], cfg.sampling.n_per_prompt_e2, pids, steps)
    e0 = json.loads((REPO_ROOT / "data" / "e0" / "summary.json").read_text(encoding="utf-8"))
    s = analysis.e4_analysis(table, e2_df, pids, rc.t_rot, e0.get(run, {}).get("t_grad"),
                             grid_cs=all_cs)
    s["judge"] = judge_settings
    s["not_judged"] = not_judged
    subset = sorted(float(c) for c in table["c"].unique()) != all_cs
    e2_sum = json.loads((REPO_ROOT / "data" / "e2" / "summary.json").read_text(encoding="utf-8"))
    e2_curves = e2_sum["runs"][run]["curves"]
    tag = "" if not subset else "_c" + "-".join(f"{c:g}" for c in s["cs"])
    out = Path(args.summary) if args.summary else REPO_ROOT / "data" / "e4" / f"summary{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_nan_to_none(json.loads(json.dumps(s, default=_json_default))),
                              indent=1), encoding="utf-8")
    print(f"wrote {out}")
    import fig_e4

    if len(s["cs"]) >= 2 and not args.cs:
        for f in fig_e4.all_figures(plt, s, e2_curves, Path(args.figdir)):
            print(f"wrote {f}")
    else:
        print("figures skipped (a subset of c selected with --cs, or fewer than 2 c)")
    for line in e4_report(s):
        print(line)
    bad = [n for n, r in s["phi"].items() if not r["prop4"]["all_ok"]]
    if bad:
        print(f"PROPOSITION 4 VIOLATED for phi {bad}: a bug, not a finding. Stop and report.")
        return 3
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["e0", "e2", "e4", "e5"])
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--root", default=None, help="where data/nodes lives (default: repo root)")
    ap.add_argument("--max-t", type=int, default=None, help="restrict the grid (plumbing checks)")
    ap.add_argument("--n-per-prompt", type=int, default=None)
    ap.add_argument("--figdir", default=str(REPO_ROOT / "figures"))
    ap.add_argument("--summary", default=None, help="default data/<what>/summary.json")
    ap.add_argument("--judge-root", default=None, help="e4: judge outputs (default data/judge)")
    ap.add_argument("--cs", nargs="+", type=float, default=None,
                    help="e4: analyse only these c (e.g. --cs 5); summary_c<..>.json, no figures")
    ap.add_argument("--judged-only", action="store_true",
                    help="e4: analyse only the c values whose nodes are all judged; list the rest")
    ap.add_argument("--slide", action="store_true",
                    help="e2: only write fig_e2_all_slide from the existing summary (nothing is "
                         "recomputed, no other file is written)")
    ap.add_argument("--talk", action="store_true",
                    help="e2: only write fig_e2_all_talk (presentation_slides) from the existing "
                         "summary (nothing is recomputed, no other file is written)")
    args = ap.parse_args()
    cfg = load_config()
    if args.what == "e2" and args.talk:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        style(plt)
        summary = json.loads(Path(args.summary or REPO_ROOT / "data" / "e2" / "summary.json")
                             .read_text(encoding="utf-8"))
        for f in fig_all_talk(plt, summary, Path(args.figdir)):
            print(f"wrote {f}")
    elif args.what == "e2" and args.slide:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        style(plt)
        summary = json.loads(Path(args.summary or REPO_ROOT / "data" / "e2" / "summary.json")
                             .read_text(encoding="utf-8"))
        for f in fig_all_slide(plt, summary, Path(args.figdir)):
            print(f"wrote {f}")
    elif args.what == "e2":
        run_e2(args, cfg)
    elif args.what == "e4":
        raise SystemExit(run_e4(args, cfg))
    else:
        raise NotImplementedError(f"figures {args.what}: later task")


if __name__ == "__main__":
    main()
