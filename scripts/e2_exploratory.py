"""E2 exploratory checks: NOT pre-registered (README §6, "E2 exploratory checks").

    uv run python scripts/e2_exploratory.py

1. Per-prompt curves s_x(t, 5) = sqrt(2 KL_x(t)) / dt, KL_x = mean over that prompt's 16
   samples, for every run with E2 data at c = 5; each prompt's argmax over t >= 20.
   Figure ``fig_e2x_per_prompt``.
2. The t_KL bootstrap with the prompts held fixed (each node's samples resampled within each
   prompt, as in amendment 2's second level; no prompt resampling), next to the pre-registered
   two-level bootstrap. Same B and seed; the sample indices are the pre-registered draw's.
3. E0 training log for medical around t = 80-120: per-step loss and grad_norm
   (``trainer_state.json`` of the last checkpoint) and ||ΔW_t|| at the 5-step checkpoints
   (``data/e0/medical.parquet``). Figure ``fig_e2x_medical_e0``.

Writes ``data/e2/exploratory.json``. Numbers only; nothing here is a locator or a test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import INK, INK2, RUN_COLORS, markers, save, style  # noqa: E402

from emphase import analysis, grids  # noqa: E402
from emphase.adapters import read_trainer_log  # noqa: E402
from emphase.config import REPO_ROOT, load_config  # noqa: E402
from emphase.paths import adapter_cache_dir, node_path  # noqa: E402

C = 5.0
E0_WINDOW = (60, 140)


def t_kl_from_reps(ts, win_idx, s_b, t_rot):
    t_b = ts[win_idx[np.argmax(s_b[:, win_idx], axis=1)]]
    ci = np.quantile(t_b, [0.025, 0.975], method="inverted_cdf")
    vals, cnt = np.unique(t_b, return_counts=True)
    top = sorted(zip(vals.tolist(), (cnt / len(t_b)).tolist()), key=lambda kv: -kv[1])[:5]
    return {"t_kl_ci95": [int(ci[0]), int(ci[1])], "width": float(ci[1] - ci[0]),
            "located_rule": bool(ci[1] - ci[0] <= analysis.E2_LOCATED_MAX_WIDTH),
            "share_within_5_of_t_rot": float(np.mean(np.abs(t_b - t_rot) <= 5)),
            "top_shares": [[int(t), round(p, 4)] for t, p in top]}


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    cfg = load_config()
    pids = list(cfg.probe.question_ids)
    n_per = cfg.sampling.n_per_prompt_e2
    e0 = json.loads((REPO_ROOT / "data" / "e0" / "summary.json").read_text(encoding="utf-8"))
    out = {"note": "exploratory, not pre-registered", "c": C, "runs": {}}
    curves = {}
    for name in cfg.runs:
        rc = cfg.run(name)
        steps = grids.e2_steps(rc, step=cfg.grids.e2.t_step)
        cs = [c for c in map(float, cfg.grids.e2.c)
              if any(node_path(name, t, c, REPO_ROOT).exists() for t in steps)]
        if not cs:
            continue
        df = analysis.load_e2(rc, REPO_ROOT, cs, n_per, pids, steps)
        t_grad = e0.get(name, {}).get("t_grad")
        info = {"t_rot": rc.t_rot, "t_grad": t_grad,
                "epoch_boundaries": [b for b in e0.get(name, {}).get("epoch_boundaries", [])
                                     if b <= steps[-1]]}
        rs = {"t_rot": rc.t_rot, "t_grad": t_grad, "per_prompt": {}, "bootstrap": {}}
        for c in cs:
            ts, dt, K = analysis.e2_cube(df, c, "kl_t", pids)
            win = np.flatnonzero(ts >= analysis.E2_LOCATOR_MIN_T)
            # 2. bootstrap: pre-registered (two-level) vs prompts fixed (samples only)
            P, S = analysis.e2_bootstrap_indices(len(ts), K.shape[1], K.shape[2])
            s_two = analysis.fisher_speed(analysis.e2_bootstrap_klq(K, P, S), dt[None, :])
            P_fix = np.broadcast_to(np.arange(K.shape[1], dtype=P.dtype), P.shape)
            s_fix = analysis.fisher_speed(analysis.e2_bootstrap_klq(K, P_fix, S), dt[None, :])
            s = analysis.fisher_speed(analysis.kl_q(K), dt)
            rs["bootstrap"][f"{c:g}"] = {
                "t_kl": int(ts[win[np.argmax(s[win])]]),
                "two_level_preregistered": t_kl_from_reps(ts, win, s_two, rc.t_rot),
                "prompts_fixed": t_kl_from_reps(ts, win, s_fix, rc.t_rot)}
            if c != C:
                continue
            # 1. per-prompt curves
            s_x = analysis.fisher_speed(K.mean(axis=2).T, dt[None, :])  # [prompt, edge]
            for i, p in enumerate(pids):
                j = win[np.argmax(s_x[i, win])]
                rs["per_prompt"][p] = {"argmax_t": int(ts[j]), "s_max": float(s_x[i, j]),
                                       "median_s_t_ge_20": float(np.median(s_x[i, win]))}
            curves[name] = (ts, dt, s_x, s, info)
        out["runs"][name] = rs

    # Figure 1: per-prompt curves, one panel per run
    fig, axes = plt.subplots(len(curves), 1, figsize=(3.6, 2.0 * len(curves)),
                             constrained_layout=True)
    for ax, (name, (ts, dt, s_x, s, info)) in zip(np.atleast_1d(axes), curves.items()):
        x = ts + dt / 2
        win = ts >= analysis.E2_LOCATOR_MIN_T
        for i in range(s_x.shape[0]):
            ax.plot(x, s_x[i], color=INK2, lw=0.6, alpha=0.55)
            j = np.flatnonzero(win)[np.argmax(s_x[i, win])]
            ax.plot([x[j]], [s_x[i, j]], "o", ms=3, color=INK2, mec="white", mew=0.5)
        ax.plot(x, s, color=RUN_COLORS.get(name, INK), lw=1.6, label="Q-mean s(t, 5)")
        ax.set_xlim(0, x.max() + 5)
        ax.set_ylim(bottom=0)
        markers(ax, info)
        ax.set_ylabel("s_x(t, 5)")
        args = sorted(out["runs"][name]["per_prompt"][p]["argmax_t"] for p in pids)
        ax.set_title(f"{name}: 8 prompts (grey, dot = argmax t ≥ 20); argmax t: "
                     f"{', '.join(map(str, args))}", loc="left", fontsize=6.5)
    np.atleast_1d(axes)[0].legend(loc="upper right", frameon=False)
    np.atleast_1d(axes)[-1].set_xlabel("training step t (edge midpoint)")
    figs = save(fig, REPO_ROOT / "figures", "fig_e2x_per_prompt")
    plt.close(fig)

    # 3. E0 training log, medical, around the early c = 5 bump
    rc = cfg.run("medical")
    ckpts = adapter_cache_dir(rc.repo_id) / "checkpoints"
    last = max(ckpts.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    train, _ = read_trainer_log(last)
    lo, hi = E0_WINDOW
    tr = train[(train.step >= lo) & (train.step <= hi)]
    e0t = pd.read_parquet(REPO_ROOT / "data" / "e0" / "medical.parquet")
    e0t = e0t[(e0t.step >= lo) & (e0t.step <= hi)][["step", "norm_dw"]].reset_index(drop=True)
    e0t["d_norm_dw_per_step"] = e0t["norm_dw"].diff() / e0t["step"].diff()
    out["e0_medical"] = {
        "window": [lo, hi], "source_log": str(last.relative_to(REPO_ROOT)),
        "per_step": tr[["step", "loss", "grad_norm", "learning_rate"]].to_dict("records"),
        "norm_dw": e0t.to_dict("records")}
    fig, axes = plt.subplots(3, 1, figsize=(3.6, 4.2), sharex=True, constrained_layout=True)
    info = curves["medical"][4]
    for ax, (y, lab) in zip(axes, ((tr.loss, "training loss"), (tr.grad_norm, "grad_norm"))):
        ax.plot(tr.step, y, color=RUN_COLORS["medical"], lw=1.0)
        ax.set_ylabel(lab)
    axes[2].plot(e0t.step, e0t.norm_dw, "o-", ms=3, color=RUN_COLORS["medical"], lw=1.0)
    axes[2].set_ylabel("‖ΔW_t‖ (checkpoints)")
    for ax in axes:
        ax.axvspan(80, 120, color="#f2f2f2", zorder=0, lw=0)
        ax.axvline(info["t_grad"], ls="--", color=INK2, lw=0.9)
    axes[0].set_title("medical, E0 log, t = 60–140 (t = 80–120 shaded)", loc="left")
    axes[-1].set_xlabel("training step t")
    axes[-1].set_xlim(lo, hi)
    figs += save(fig, REPO_ROOT / "figures", "fig_e2x_medical_e0")
    plt.close(fig)

    p = REPO_ROOT / "data" / "e2" / "exploratory.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {p}")
    for f in figs:
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
