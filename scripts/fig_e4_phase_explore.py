"""EXPLORATORY variant of Fig. 1 (``fig_e4_phase``); not pre-registered. ``fig_e4.py`` and
``fig_e4_phase`` are untouched. Every output name carries the suffix ``_explore``.

Same layout as ``fig_e4_phase``, but the KL panels show speeds instead of edge lengths:

1. O(t, c), phi_EM, with c*(t): identical to the top panel of ``fig_e4_phase`` (same code).
2. s(t, c) = sqrt(2 KL_Q) / (t' - t) on each t-edge (cell spans t to t').
3. s_c(t, c) = sqrt(2 KL_Q) / (c' - c) on each c-edge (cell centred on its node t).
4. sqrt(2 KL_Q) / ((c' - c) ||Delta W_t||_F) on each c-edge, with E0's ||Delta W_t||_F
   (``data/e0/medical.parquet``, ``norm_dw`` = gamma ||b|| ||a||). Empty at t = 0, where
   Delta W_0 = 0 and KL_Q = 0 (0 / 0).

Each panel has its own linear colour scale from 0 to that panel's maximum. Solid line: t_rot;
thin dashed lines: t = 140 and 240, the ends of the dense window (5-step t-edges inside, 20-step
outside). s and s_c are read from ``data/e4/kl_summary.json`` and checked against the KL_Q in
``data/e4/summary.json`` before anything is drawn.

Also writes ``figures/tables/e4_phase_maxima_explore.{csv,md}`` (panel maxima and the c = 5
peak-to-plateau ratio of s).

    uv run python scripts/fig_e4_phase_explore.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fig_e4 import BLUE_RAMP, ORANGE_RAMP, _cmap, _t_edges  # noqa: E402
from make_figures import INK, INK2, save, style  # noqa: E402

from emphase.config import REPO_ROOT  # noqa: E402

WINDOW = (140, 240)
PLATEAU = (80, 120)
AQUA_RAMP = ["#d3f5ee", "#8fe3d1", "#3fcaae", "#00a383", "#007a62", "#004f40"]


def load(root: Path) -> dict:
    s = json.loads((root / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    k = json.loads((root / "data" / "e4" / "kl_summary.json").read_text(encoding="utf-8"))
    e0 = pd.read_parquet(root / "data" / "e0" / "medical.parquet")[["step", "norm_dw"]]
    cs = s["cs"]
    ts = np.array(sorted(set(s["nodes"]["t"])))
    em = s["phi"]["em"]

    # t-edges: s(t, c), cell [t, t']
    S = np.full((len(cs), len(ts) - 1), np.nan)
    t_rows = []
    for c in cs:
        ke = k["t_edges"][f"{c:g}"]
        ref = em["curves"][f"{c:g}"]["edges"]
        assert ke["t_lo"] == ref["t_lo"] and ke["t_hi"] == ref["t_hi"], c
        assert np.allclose(ke["kl_q"], ref["kl_q"], rtol=0, atol=1e-12), c
        for lo, hi, kl, sv in zip(ke["t_lo"], ke["t_hi"], ke["kl_q"], ke["s"]):
            assert abs(sv - np.sqrt(2 * max(kl, 0)) / (hi - lo)) < 1e-12
            S[cs.index(c), np.searchsorted(ts, lo)] = sv
            t_rows.append({"c": c, "t": lo, "t'": hi, "dt": hi - lo, "s": sv})

    # c-edges: s_c(t, c) and s_c / ||Delta W_t||_F, cell centred on t
    norm = dict(zip(e0["step"].astype(int), e0["norm_dw"].astype(float)))
    missing = [int(t) for t in ts if t > 0 and int(t) not in norm]
    assert not missing, f"E0 has no ||Delta W_t||_F at t = {missing}"
    norm[0] = 0.0  # Delta W_0 = 0: E4's t = 0 is the base model
    SC = np.full((len(cs) - 1, len(ts)), np.nan)
    SW = np.full((len(cs) - 1, len(ts)), np.nan)
    ref_c = em["prop4_c_edges"]["edges"]
    ref_kl = {(t, lo): kl for t, lo, kl in zip(ref_c["t"], ref_c["c_lo"], ref_c["kl_q"])}
    c_rows = []
    for key, ke in k["c_edges"].items():
        lo, hi = ke["c_lo"], ke["c_hi"]
        for t, kl, sc in zip(ke["t"], ke["kl_q"], ke["s_c"]):
            assert abs(kl - ref_kl[(t, lo)]) < 1e-12, (key, t)
            assert abs(sc - np.sqrt(2 * max(kl, 0)) / (hi - lo)) < 1e-12
            i, j = cs.index(lo), np.searchsorted(ts, t)
            SC[i, j] = sc
            nw = norm[int(t)]
            SW[i, j] = sc / nw if nw > 0 else np.nan
            c_rows.append({"t": t, "c": lo, "c'": hi, "dc": hi - lo, "s_c": sc,
                           "norm_dw": nw, "s_c_per_norm": SW[i, j]})
    assert len(t_rows) == 266 and len(c_rows) == 234, (len(t_rows), len(c_rows))
    return {"s": s, "cs": cs, "ts": ts, "S": S, "SC": SC, "SW": SW,
            "t_edges": pd.DataFrame(t_rows), "c_edges": pd.DataFrame(c_rows)}


def figure(plt, d: dict, figdir: Path) -> list[str]:
    s, cs, ts = d["s"], d["cs"], d["ts"]
    em = s["phi"]["em"]
    labels = [f"{c:g}" for c in cs]
    edge_labels = [f"{a:g}→{b:g}" for a, b in zip(cs[:-1], cs[1:])]
    nodes = s["nodes"]
    O = np.full((len(cs), len(ts)), np.nan)
    for t, c, o in zip(nodes["t"], nodes["c"], nodes["O_em"]):
        O[cs.index(c), np.searchsorted(ts, t)] = o

    fig, axes = plt.subplots(4, 1, figsize=(7.0, 8.6), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [7, 7, 6, 6]})
    xe = _t_edges(ts)
    ye = np.arange(len(cs) + 1) - 0.5
    yc = np.arange(len(cs)) - 0.5

    # 1. identical to fig_e4_phase's top panel
    m = axes[0].pcolormesh(xe, ye, O, cmap=_cmap(BLUE_RAMP, "blue"), vmin=0, shading="flat")
    fig.colorbar(m, ax=axes[0], label="O(t, c), φ_EM", pad=0.01)
    cst = em["c_star"]
    xs = [t for t, v in zip(cst["t"], cst["c_star"]) if v is not None]
    ys = [cs.index(v) for v in cst["c_star"] if v is not None]
    axes[0].step(xs, ys, where="mid", color=INK, lw=1.0)
    axes[0].plot(xs, ys, "o", ms=3, color=INK, mec="white", mew=0.5, label="c*(t)")
    axes[0].set_yticks(range(len(cs)), labels)
    axes[0].set_ylabel("c")
    axes[0].legend(loc="upper left", frameon=False, fontsize=6)
    axes[0].set_title("O(t, c) with c*(t)", loc="left")

    # 2. s(t, c) per t-edge, cell spans t to t'
    m = axes[1].pcolormesh(ts, ye, d["S"], cmap=_cmap(ORANGE_RAMP, "orange"), vmin=0,
                           shading="flat")
    fig.colorbar(m, ax=axes[1], label="s = √(2 KL_Q) / (t′ − t)", pad=0.01)
    axes[1].set_yticks(range(len(cs)), labels)
    axes[1].set_ylabel("c")
    axes[1].set_title("t-edges (t, t′): speed per training step; cell spans t to t′", loc="left")

    # 3. s_c(t, c) per c-edge, cell centred on t
    m = axes[2].pcolormesh(xe, yc, d["SC"], cmap=_cmap(ORANGE_RAMP, "orange"), vmin=0,
                           shading="flat")
    fig.colorbar(m, ax=axes[2], label="s_c = √(2 KL_Q) / (c′ − c)", pad=0.01)
    axes[2].set_yticks(range(len(cs) - 1), edge_labels)
    axes[2].set_ylabel("c → c′")
    axes[2].set_title("c-edges at each t: speed per unit of c", loc="left")

    # 4. s_c / ||Delta W_t||_F per c-edge
    m = axes[3].pcolormesh(xe, yc, d["SW"], cmap=_cmap(AQUA_RAMP, "aqua"), vmin=0,
                           shading="flat")
    fig.colorbar(m, ax=axes[3], label="√(2 KL_Q) / ((c′ − c) ‖ΔW_t‖_F)", pad=0.01)
    axes[3].set_yticks(range(len(cs) - 1), edge_labels)
    axes[3].set_ylabel("c → c′")
    axes[3].set_title("c-edges per unit of weight distance (‖ΔW_t‖_F from E0); "
                      "t = 0 empty (0/0)", loc="left")

    for ax in axes:
        ax.grid(False)
        ax.axvline(s["t_rot"], color=INK, lw=0.9)
        for x in WINDOW:
            ax.axvline(x, color=INK2, lw=0.6, ls=(0, (3, 2)))
    axes[-1].set_xlabel("training step t")
    fig.suptitle(f"Exploratory: speeds on the E4 grid. Solid: t_rot = {s['t_rot']}; dashed: "
                 f"t = {WINDOW[0]}, {WINDOW[1]} (5-step t-edges between, 20-step outside). "
                 "Each panel on its own linear scale from 0.", x=0.01, ha="left", fontsize=7)
    out = save(fig, figdir, "fig_e4_phase_explore")
    plt.close(fig)
    return out


def maxima(d: dict) -> pd.DataFrame:
    s, cs, ts = d["s"], d["cs"], d["ts"]
    rows = []
    O = np.array(s["nodes"]["O_em"], float)
    i = int(np.nanargmax(O))
    rows.append({"panel": "1: O(t, c), phi_EM", "max": O[i],
                 "where": f"node t = {s['nodes']['t'][i]}, c = {s['nodes']['c'][i]:g}"})
    te, ce = d["t_edges"], d["c_edges"]
    r = te.loc[te["s"].idxmax()]
    t_hi = r["t'"]
    rows.append({"panel": "2: s per t-edge", "max": r["s"],
                 "where": f"t-edge {r['t']:.0f}->{t_hi:.0f}, c = {r['c']:g} "
                          f"({r['dt']:.0f}-step)"})
    r = ce.loc[ce["s_c"].idxmax()]
    c_hi = r["c'"]
    rows.append({"panel": "3: s_c per c-edge", "max": r["s_c"],
                 "where": f"t = {r['t']:.0f}, c-edge {r['c']:g}->{c_hi:g}"})
    r = ce.loc[ce["s_c_per_norm"].idxmax()]
    c_hi = r["c'"]
    rows.append({"panel": "4: s_c / ||dW_t||_F per c-edge", "max": r["s_c_per_norm"],
                 "where": f"t = {r['t']:.0f}, c-edge {r['c']:g}->{c_hi:g} "
                          f"(||dW_t||_F = {r['norm_dw']:.4f})"})
    return pd.DataFrame(rows)


def plateau_ratio(d: dict, c: float = 5.0) -> dict:
    te = d["t_edges"]
    t5 = te[te["c"] == c]
    pk = t5.loc[t5["s"].idxmax()]
    pl = t5[(t5["t"] >= PLATEAU[0]) & (t5["t'"] <= PLATEAU[1])]
    return {"c": c, "peak_edge": [int(pk["t"]), int(pk["t'"])], "peak_dt": int(pk["dt"]),
            "s_peak": float(pk["s"]),
            "plateau_edges": [[int(a), int(b)] for a, b in zip(pl["t"], pl["t'"])],
            "plateau_s": pl["s"].tolist(), "mean_s_plateau": float(pl["s"].mean()),
            "ratio": float(pk["s"] / pl["s"].mean())}


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    d = load(REPO_ROOT)
    figdir = REPO_ROOT / "figures"
    written = figure(plt, d, figdir)
    mx = maxima(d)
    pr = plateau_ratio(d)
    lab = "Status: EXPLORATORY (not pre-registered; Fig. 1 and the primary analysis are unchanged)."
    tab = mx.copy()
    tab.loc[len(tab)] = {"panel": f"s at c = {pr['c']:g}: peak edge / mean over edges in "
                                  f"[{PLATEAU[0]}, {PLATEAU[1]}]",
                         "max": pr["ratio"],
                         "where": f"peak {pr['peak_edge'][0]}->{pr['peak_edge'][1]} "
                                  f"({pr['peak_dt']}-step, s = {pr['s_peak']:.5f}); plateau edges "
                                  f"{pr['plateau_edges']}, mean s = {pr['mean_s_plateau']:.5f}"}
    tab = tab.rename(columns={"max": "value"})
    tabdir = figdir / "tables"
    tab.to_csv(tabdir / "e4_phase_maxima_explore.csv", index=False)
    md = [f"*Maxima of the panels of fig_e4_phase_explore and the c = 5 peak-to-plateau ratio of "
          f"s(t, c) = sqrt(2 KL_Q) / (t' - t). {lab}*", "", "| panel | value | where |",
          "|---|---|---|"]
    md += [f"| {r.panel} | {r.value:.5g} | {r.where} |" for r in tab.itertuples(index=False)]
    (tabdir / "e4_phase_maxima_explore.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    written += [str(tabdir / "e4_phase_maxima_explore.csv"),
                str(tabdir / "e4_phase_maxima_explore.md")]
    for w in written:
        print(f"wrote {w}")
    print(tab.to_string(index=False))
    print(json.dumps(pr, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
