"""The joint E2/E4 bootstrap replicates behind amendment 3's D_KL and D_rot (phi_EM, c = 5 and 1),
for the histogram ``fig_e4_joint_hist`` (``scripts/fig_e4.py``). Added 2026-12-04 after seeing the
E4 results: it recomputes pre-registered replicates with the pre-registered code and settings
(``analysis.e4_curve``, ``analysis.e2_t_kl_replicates``, the shared prompt draw, B = 2000) and
checks that they reproduce ``data/e4/summary.json`` exactly before writing anything; it adds no
estimator. The shares of t_KL replicates near 210 and near 95-100 are a new, exploratory summary.

Writes ``data/e4/joint_replicates.npz`` (t0_b, t_kl_b, D_KL_b, D_rot_b per c) and
``data/e4/joint_replicates.json`` (the reproduction check and the t_KL shares). Reads the E4
nodes at c = 1, 5, their judge files and E2's medical nodes. No model, GPU or API call.

    uv run python scripts/e4_joint_replicates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import analysis, e4, grids, order
from emphase.config import REPO_ROOT, load_config

CS = (5.0, 1.0)
NEAR_210 = (205, 215)  # |t_KL - 210| <= 5
NEAR_95_100 = (90, 105)  # 95-100 +- 5


def main() -> int:
    cfg = load_config()
    run = "medical"
    rc = cfg.run(run)
    pids = list(cfg.probe.question_ids)
    s = json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    nodes = [n for n in e4.run_nodes(cfg, run) if float(n.c) in CS]
    shape = e4.default_shape(cfg, pids)
    samples = pd.concat([e4.read_e4_node(n, REPO_ROOT, shape).drop(
        columns=["prompt_ids", "completion_ids"], errors="ignore") for n in nodes],
        ignore_index=True)
    judged, _ = order.load_judge_dists(REPO_ROOT / "data" / "judge", run)
    grid = {(int(n.t), float(n.c)) for n in nodes}
    judged = judged[[(int(t), float(c)) in grid for t, c in zip(judged["t"], judged["c"])]]
    table = order.sample_table(samples, judged)
    steps = grids.e2_steps(rc, step=cfg.grids.e2.t_step)
    e2_df = analysis.load_e2(rc, REPO_ROOT, list(CS), cfg.sampling.n_per_prompt_e2, pids, steps)
    P = analysis.shared_prompt_indices(len(pids), s["B"])

    arrays, info, ok_all = {}, {}, True
    for c in CS:
        key = f"{c:g}"
        cu, arr = analysis.e4_curve(table, c, pids, "phi_em", P, s["seed_samples"])
        t_kl, t_kl_b = analysis.e2_t_kl_replicates(e2_df, c, pids, P)
        j = analysis.joint_differences(cu["t_O"], arr["t0_b"], t_kl, t_kl_b, s["t_rot"], s["t_grad"])
        ref = s["phi"]["em"]["joint"][key]
        diffs = {k: float(np.max(np.abs(np.subtract(j[k], ref[k]))))
                 for k in ("D_KL", "D_KL_ci95", "D_rot", "D_rot_ci95", "share_abs_D_KL_lt_abs_D_rot")}
        ok = all(v <= 1e-9 for v in diffs.values()) and t_kl == ref["t_kl"]
        ok_all &= ok
        d_kl_b, d_rot_b = arr["t0_b"] - t_kl_b, arr["t0_b"] - s["t_rot"]
        arrays.update({f"c{key}_t0_b": arr["t0_b"], f"c{key}_t_kl_b": t_kl_b,
                       f"c{key}_D_KL_b": d_kl_b, f"c{key}_D_rot_b": d_rot_b})
        n = t_kl_b.size
        near210 = (t_kl_b >= NEAR_210[0]) & (t_kl_b <= NEAR_210[1])
        early = (t_kl_b >= NEAR_95_100[0]) & (t_kl_b <= NEAR_95_100[1])
        closer = np.abs(d_kl_b) < np.abs(d_rot_b)
        info[key] = {
            "t_O": cu["t_O"], "t_kl": t_kl, "reproduces_summary": ok, "max_abs_diff": diffs,
            "t_kl_counts": {int(k): int(v) for k, v in zip(*np.unique(t_kl_b, return_counts=True))},
            "share_t_kl_eq_210": float(np.mean(t_kl_b == 210)),
            "share_t_kl_near_210": float(near210.mean()),
            "share_t_kl_near_95_100": float(early.mean()),
            "share_t_kl_other": float(1 - near210.mean() - early.mean()),
            "share_closer_given_near_210": float(closer[near210].mean()) if near210.any() else None,
            "share_closer_given_near_95_100": float(closer[early].mean()) if early.any() else None,
            "D_KL_median_given_near_210": float(np.median(d_kl_b[near210])) if near210.any() else None,
            "D_KL_median_given_near_95_100": float(np.median(d_kl_b[early])) if early.any() else None,
            "n": int(n),
        }
        print(key, json.dumps(info[key], indent=1))
    if not ok_all:
        print("STOP: the recomputed replicates do not reproduce data/e4/summary.json; nothing written")
        return 3
    np.savez_compressed(REPO_ROOT / "data" / "e4" / "joint_replicates.npz", **arrays)
    out = {"label": "Pre-registered replicates (amendment 3), recomputed 2026-12-04 with the "
                    "pre-registered code; the t_KL shares are an exploratory summary added "
                    "2026-12-04 after seeing the E4 results",
           "phi": "phi_em", "B": s["B"], "near_210": list(NEAR_210), "near_95_100": list(NEAR_95_100),
           "replicates_file": "data/e4/joint_replicates.npz", "c": info}
    p = REPO_ROOT / "data" / "e4" / "joint_replicates.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
