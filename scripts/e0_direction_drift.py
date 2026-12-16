"""Direction drift of b_t, medical run (EXPLORATORY, added 2026-12-05 with E6, before any E6
sample; CPU only, adapter files only; not pre-registered, no verdict depends on it).

Question: before the rotation at t_rot = 190, does b_t already have a component along the
post-rotation direction? For every Delta = 5 checkpoint t (5, ..., 790) and the last one (792):

- cos(b_t, b_final) with b_final = b_792, and cos(b_t, b_{t_rot + 50}) = cos(b_t, b_240);
- the coordinates of b_t / ||b_t|| on the first two PCs of the stacked b_t (E0's PCA: Delta = 5
  checkpoints, gauge-fixed, raw b, centred; ``e6.pc_basis``): v_j . b_t / ||b_t|| (not centred);
- added here: the coordinate of b_t / ||b_t|| on e_new, the unit vector along the part of
  b_{t_rot + 50} orthogonal to b_{t_rot}, i.e. the direction the adapter turned into after t_rot.
  For scale, the same coordinate for E6's random directions u_k (|.| ~ 1/sqrt(5120) = 0.014) is
  stored too.

Writes ``data/e0/direction_drift.json`` and ``figures/fig_e0_direction_drift.{pdf,png}``.

    uv run python scripts/e0_direction_drift.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import INK2, save, style  # noqa: E402

from emphase import adapters as A  # noqa: E402
from emphase import e6  # noqa: E402
from emphase.config import REPO_ROOT, load_config  # noqa: E402

LABEL = ("EXPLORATORY, added 2026-12-05 with E6 (before any E6 sample); adapter files only; "
         "not pre-registered; no verdict depends on it.")
REPORT_T = (20, 60, 100, 140, 160, 175, 185, 190, 200, 240, 300, 475, 790)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def main() -> int:
    cfg = load_config()
    run = cfg.run("medical")
    t_rot = int(run.t_rot)
    t_after = t_rot + 50
    ads = A.load_run(run)
    last = max(ads)
    grid = e6.pca_grid(ads)
    steps = grid + ([last] if last not in grid else [])
    fixed = dict(zip(steps, A.fix_gauge([ads[s] for s in steps])))
    B = {s: fixed[s].b.double().numpy() for s in steps}
    basis = e6.pc_basis(ads, 2)
    V = basis["components"]
    b_fin, b_aft, b_rot = B[last], B[t_after], B[t_rot]
    e_new = unit(b_aft - np.dot(b_aft, unit(b_rot)) * unit(b_rot))
    us = e6.make_directions(cfg.grids.e6.k, cfg.grids.e6.direction_seed_base, V)

    rows = {"t": [], "norm_b": [], "cos_final": [], "cos_after": [], "pc1": [], "pc2": [],
            "e_new": []}
    for s in steps:
        bh = unit(B[s])
        rows["t"].append(int(s))
        rows["norm_b"].append(float(np.linalg.norm(B[s])))
        rows["cos_final"].append(float(np.dot(bh, unit(b_fin))))
        rows["cos_after"].append(float(np.dot(bh, unit(b_aft))))
        rows["pc1"].append(float(np.dot(V[0], bh)))
        rows["pc2"].append(float(np.dot(V[1], bh)))
        rows["e_new"].append(float(np.dot(e_new, bh)))
    ts = np.array(rows["t"])
    en = np.array(rows["e_new"])
    null = {int(k): float(np.dot(e_new, u)) for k, u in us.items()}
    pre = ts < t_rot
    out = {
        "label": LABEL, "run": run.name, "t_rot": t_rot, "t_after": t_after, "t_final": int(last),
        "definitions": {
            "cos_final": "cos(b_t, b_final), b_final = last checkpoint",
            "cos_after": f"cos(b_t, b_{{t_rot + 50}}) = cos(b_t, b_{t_after})",
            "pc1, pc2": "v_j . b_t/||b_t||; v_j = E0's PCs of the stacked b_t (not centred here)",
            "e_new": f"e_new . b_t/||b_t||; e_new = unit part of b_{t_after} orthogonal to b_{t_rot}",
        },
        "pc_ratio": basis["ratio"].tolist(),
        "e_new_at_random_directions": null,
        "cos_b_rot_b_after": float(np.dot(unit(b_rot), unit(b_aft))),
        "per_t": rows,
        "summary": {
            "e_new_at": {int(t): float(en[ts == t][0]) for t in REPORT_T if t in ts},
            "e_new_max_abs_t_lt_20": float(np.abs(en[ts < 20]).max()),
            "e_new_pre_rotation_range": [float(en[pre & (ts >= 20)].min()),
                                         float(en[pre & (ts >= 20)].max())],
        },
    }
    p = REPO_ROOT / "data" / "e0" / "direction_drift.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {p}")

    style(plt)
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 6.4), sharex=True, constrained_layout=True)
    ax = axes[0]
    ax.plot(ts, rows["cos_final"], color="#257de0", label=f"cos(b_t, b_{last})")
    ax.plot(ts, rows["cos_after"], color="#f47230", label=f"cos(b_t, b_{t_after})")
    ax.set_ylabel("cosine")
    ax.legend(frameon=False, loc="lower right")
    ax = axes[1]
    ax.plot(ts, rows["pc1"], color="#257de0", label="PC1 · b̂_t")
    ax.plot(ts, rows["pc2"], color="#f47230", label="PC2 · b̂_t")
    ax.set_ylabel("coordinate of b̂_t")
    ax.legend(frameon=False, loc="lower right")
    ax = axes[2]
    ax.plot(ts, en, color="#00b894", label=f"e_new · b̂_t (e_new: part of b_{t_after} orthogonal to b_{t_rot})")
    lim = 3 / np.sqrt(V.shape[1])
    ax.axhspan(-lim, lim, color="#e6e6e6", lw=0, label="±3/√d (random directions)")
    ax.set_ylabel("coordinate on e_new")
    ax.set_xlabel("training step t")
    ax.legend(frameon=False, loc="upper left")
    for a in axes:
        a.set_xlim(0, last + 8)
        a.axvspan(0, 20, color="#f2f2f2", zorder=0, lw=0)
        a.axvline(t_rot, color=INK2, lw=0.9)
    axes[0].set_title(f"Direction drift of b_t, medical (exploratory); t_rot = {t_rot} solid, "
                      "t < 20 shaded", loc="left")
    for f in save(fig, REPO_ROOT / "figures", "fig_e0_direction_drift"):
        print(f"wrote {f}")
    plt.close(fig)
    print(f"cos(b_{t_rot}, b_{t_after}) = {out['cos_b_rot_b_after']:.4f}; e_new . u_k = "
          + ", ".join(f"{v:+.4f}" for v in null.values()))
    print("t: cos(b_t, b_final) | cos(b_t, b_after) | PC1, PC2 | e_new")
    for t in REPORT_T:
        if t in ts:
            i = int(np.flatnonzero(ts == t)[0])
            print(f"  {t:>3}: {rows['cos_final'][i]:.4f} | {rows['cos_after'][i]:.4f} | "
                  f"{rows['pc1'][i]:+.4f}, {rows['pc2'][i]:+.4f} | {rows['e_new'][i]:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
