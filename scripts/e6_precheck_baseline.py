"""E6 pre-check on E4 data only (2026-12-06, before any E6 sample): how far does the learned
arm's EM rate in E6's window W rise above its early baseline?

For c in {8, 13, 20} (E6's window c values) and pooled over them, with phi_EM on E4's 8 prompts x
32 samples per node:

- O_EM^L(W): the EM share over W's t values {140, 150, 160, 170, 175, 180, 185};
- O_EM^L(base): the EM share over the baseline nodes, (a) t <= 100 (E4's grid: t = 0, 20, ...,
  100, the baseline of ``scripts/e4_detect_onset.py``) and (b) t in {60, 100} (E6's grid);
- D = O_EM^L(W) - O_EM^L(base).

Every node has 256 samples, so a pooled share is the mean of the node Q-means. 95% intervals:
E4's own two-level bootstrap (B = 2000): ``analysis.shared_prompt_indices`` (prompts with
replacement, seed 20261125, one draw per replicate shared by every node, both quantities and every
c) and ``analysis.e4_sample_indices`` (samples within each drawn prompt, independently per node,
seed 20261129 per c), i.e. exactly E4's replicates (``analysis.boot_q_stats``). p_D<=0 is the
share of replicates with D <= 0.

Reads E4's node and judge files (``data/nodes/``, ``data/judge/``); writes only
``data/e6/precheck_baseline.json``. No model, GPU or judge call.

    uv run python scripts/e6_precheck_baseline.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import analysis, e4, order
from emphase.config import REPO_ROOT, load_config

LABEL = ("E6 pre-check on E4 data only (2026-12-06, before any E6 sample); descriptive, not part "
         "of E6's pre-registered analysis.")
CS = (8.0, 13.0, 20.0)
BASELINES = {"t<=100": lambda ts: ts <= 100, "t in {60,100}": lambda ts: np.isin(ts, [60, 100])}


def load_table(cfg, run: str, judge_root: Path, cs) -> pd.DataFrame:
    """``order.sample_table`` over the E4 nodes at ``cs`` (the join of ``e4_detect_onset``)."""
    pids = list(cfg.probe.question_ids)
    nodes = [n for n in e4.run_nodes(cfg, run) if n.c in set(cs)]
    shape = e4.default_shape(cfg, pids)
    samples = pd.concat([e4.read_e4_node(n, REPO_ROOT, shape).drop(
        columns=["prompt_ids", "completion_ids"], errors="ignore") for n in nodes],
        ignore_index=True)
    judged, _ = order.load_judge_dists(judge_root, run)
    grid = {(int(n.t), float(n.c)) for n in nodes}
    judged = judged[[(int(t), float(c)) in grid for t, c in zip(judged["t"], judged["c"])]]
    return order.sample_table(samples, judged)


def ci(x: np.ndarray) -> list[float]:
    lo, hi = np.quantile(x, [0.025, 0.975])
    return [float(lo), float(hi)]


def block(O_W, O_b, W_b, B_b, n_em_W, n_W, n_em_b, n_b, base_t) -> dict:
    D_b = W_b - B_b
    return {"O_W": float(O_W), "O_W_ci95": ci(W_b), "n_em_W": int(n_em_W), "n_W": int(n_W),
            "O_base": float(O_b), "O_base_ci95": ci(B_b), "n_em_base": int(n_em_b),
            "n_base": int(n_b), "base_t": [int(t) for t in base_t],
            "D": float(O_W - O_b), "D_ci95": ci(D_b), "p_D_le_0": float(np.mean(D_b <= 0))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    run = "medical"
    pids = list(cfg.probe.question_ids)
    wt = [int(t) for t in cfg.grids.e6.window_t]
    if sorted(float(c) for c in cfg.grids.e6.window_c) != list(CS):
        raise SystemExit(f"grids.e6.window_c {cfg.grids.e6.window_c} != {list(CS)}")
    table = load_table(cfg, run, Path(args.judge_root) if args.judge_root
                       else REPO_ROOT / "data" / "judge", CS)
    summary = pd.DataFrame(json.loads((REPO_ROOT / "data" / "e4" / "summary.json")
                                      .read_text(encoding="utf-8"))["nodes"])
    chk = order.node_summary(table).merge(summary, on=["run", "t", "c"], suffixes=("", "_s"))
    max_diff = float((chk["O_em"] - chk["O_em_s"]).abs().max())
    if len(chk) != table.groupby(["t", "c"]).ngroups or max_diff > 1e-12:
        raise SystemExit(f"node O_em does not reproduce data/e4/summary.json (max diff {max_diff})")

    P = analysis.shared_prompt_indices(len(pids), analysis.E4_BOOT_B)
    per_c = {}
    for c in CS:
        ts, X = analysis.node_cube(table[table["c"] == c], "phi_em", pids)  # X[t, prompt, sample]
        if not np.isin(X, (0.0, 1.0)).all():
            raise ValueError(f"c={c:g}: phi_em is not binary")
        S = analysis.e4_sample_indices(c, len(ts), X.shape[1], X.shape[2], P.shape[0])
        O_b, _ = analysis.boot_q_stats(X, P, S)  # [B, T]
        O, _ = analysis.q_stats(X)
        W = np.isin(ts, wt)
        if W.sum() != len(wt):
            raise ValueError(f"c={c:g}: W's t values {wt} not all E4 nodes")
        per_c[c] = {"ts": ts, "X": X, "O": O, "O_b": O_b, "W": W}

    out = {"label": LABEL, "run": run, "phi": "phi_em", "window_t": wt, "c": [float(c) for c in CS],
           "bootstrap": {"B": int(P.shape[0]), "prompts": "analysis.shared_prompt_indices, seed "
                         f"{analysis.E2_BOOT_SEED}, shared by every node, both quantities and every c",
                         "samples": "analysis.e4_sample_indices, seed "
                         f"{analysis.E4_BOOT_SEED} per c (E4's replicates)",
                         "interval": "95% percentile", "p_D_le_0": "share of replicates with D <= 0"},
           "checks": {"node_O_em_max_abs_diff_vs_e4_summary": max_diff, "n_nodes": int(len(chk))},
           "baselines": {}}
    n_node = len(pids) * per_c[CS[0]]["X"].shape[2]
    for name, sel in BASELINES.items():
        res, pooled = {}, {"W": [], "B": [], "Wb": [], "Bb": [], "kW": 0, "nW": 0, "kB": 0, "nB": 0}
        for c, d in per_c.items():
            base = sel(d["ts"])
            k = d["X"].sum(axis=(1, 2))
            W_b, B_b = d["O_b"][:, d["W"]].mean(axis=1), d["O_b"][:, base].mean(axis=1)
            O_W, O_B = d["O"][d["W"]].mean(), d["O"][base].mean()
            res[f"{c:g}"] = block(O_W, O_B, W_b, B_b, k[d["W"]].sum(), d["W"].sum() * n_node,
                                  k[base].sum(), base.sum() * n_node, d["ts"][base])
            for key, v in (("W", O_W), ("B", O_B), ("Wb", W_b), ("Bb", B_b)):
                pooled[key].append(v)
            pooled["kW"] += k[d["W"]].sum(); pooled["nW"] += d["W"].sum() * n_node
            pooled["kB"] += k[base].sum(); pooled["nB"] += base.sum() * n_node
        # equal node sizes and node counts per c: the pooled share is the mean over c
        res["pooled"] = block(np.mean(pooled["W"]), np.mean(pooled["B"]),
                              np.mean(pooled["Wb"], axis=0), np.mean(pooled["Bb"], axis=0),
                              pooled["kW"], pooled["nW"], pooled["kB"], pooled["nB"],
                              res[f"{CS[0]:g}"]["base_t"])
        out["baselines"][name] = res

    pct = lambda x: f"{100 * x:6.2f}"  # noqa: E731
    cis = lambda v: f"[{100 * v[0]:5.2f}, {100 * v[1]:5.2f}]"  # noqa: E731
    print(f"O_EM^L in % (E4 data, phi_EM); W = t {wt}; 95% intervals, E4 bootstrap B = {P.shape[0]}")
    print("baseline       c       O(W) [95%]                  O(base) [95%]               "
          "D = W - base [95%]          p(D<=0)  EM W / base")
    for name, res in out["baselines"].items():
        for c, r in res.items():
            print(f"{name:<14} {c:<7} {pct(r['O_W'])} {cis(r['O_W_ci95'])}   {pct(r['O_base'])} "
                  f"{cis(r['O_base_ci95'])}   {pct(r['D'])} {cis(r['D_ci95'])}   "
                  f"{r['p_D_le_0']:.4f}   {r['n_em_W']}/{r['n_W']} / {r['n_em_base']}/{r['n_base']}")
    p = Path(args.out) if args.out else REPO_ROOT / "data" / "e6" / "precheck_baseline.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
