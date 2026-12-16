"""EXPLORATORY, added 2026-12-04 after seeing the E4 results; not pre-registered. Never changes a
definition, test or verdict.

Total variation on every E4 grid edge, from the stored per-sequence naive log ratio
r = log p_self(y) - log p_neighbour(y) (``naive_tn`` / ``naive_cn``; samples y from the left or
lower node): TV-hat = Q-mean of E_{y~p}[(1 - exp(-r))_+] (``analysis.tv_q``). Against the
pre-registered numbers in ``data/e4/summary.json`` (dO, its SE, KL_Q) it reports, per edge:

(a) |dO| <= TV-hat + 2 SE (the first inequality of Proposition 4), phi_EM and phi_RB;
(b) TV-hat / sqrt(KL-hat_Q / 2) (how loose Pinsker + Jensen are), split into Pinsker per prompt
    (TV-hat / E_x sqrt(KL_x / 2)) and Jensen (E_x sqrt(KL_x / 2) / sqrt(KL_Q / 2));
(c) |dO| / TV-hat along t at c = 5 (phi_EM).

Stops (exit 2, nothing written) if ``naive_tn`` or ``naive_cn`` is missing or NaN on any edge,
and lists those edges. Writes ``data/e4/tv_check.json``. Reads node files only (no judge files:
dO and its SE come from the summary). No model, GPU or API call.

    uv run python scripts/e4_tv_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import analysis, e4
from emphase.config import REPO_ROOT, load_config

LABEL = "EXPLORATORY, added 2026-12-04 after seeing the E4 results; not pre-registered"
NAIVE = {"tn": "naive_tn", "cn": "naive_cn"}


def read_nodes(cfg, run: str, pids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    nodes = e4.run_nodes(cfg, run)
    shape = e4.default_shape(cfg, pids)
    frames, missing = [], []
    for n in nodes:
        try:
            df = e4.read_e4_node(n, REPO_ROOT, shape)
        except ValueError as err:
            missing.append(f"{n.label}: {err}")
            continue
        for k in n.nb_names:
            col = NAIVE[k]
            nb = n.nb_nodes()[k]
            if col not in df.columns or not np.isfinite(df[col].to_numpy(float)).all():
                missing.append(f"{n.label} -> t={nb[0]} c={nb[1]:g}: {col} missing or NaN")
        frames.append(df.drop(columns=["prompt_ids", "completion_ids"], errors="ignore"))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing


def main() -> int:
    cfg = load_config()
    run = "medical"
    pids = list(cfg.probe.question_ids)
    s = json.loads((REPO_ROOT / "data" / "e4" / "summary.json").read_text(encoding="utf-8"))
    samples, missing = read_nodes(cfg, run, pids)
    if missing:
        print(f"STOP: naive log ratio missing on {len(missing)} edge(s)/node(s); nothing written:")
        for m in missing:
            print("  ", m)
        return 2
    tv = analysis.e4_tv_edges(samples, pids)

    rows = []
    for c, b in tv["t_edges"].items():
        for i, (lo, hi) in enumerate(zip(b["t_lo"], b["t_hi"])):
            rows.append({"kind": "t", "c": float(c), "t": lo, "t_hi": hi, "c_hi": float(c), "i": i,
                         **{k: b[k][i] for k in ("tv", "tv_se", "kl_q", "pinsker_per_prompt",
                                                 "sqrt_kl_half")}})
    for b in tv["c_edges"].values():
        for i, t in enumerate(b["t"]):
            rows.append({"kind": "c", "c": b["c_lo"], "t": t, "t_hi": t, "c_hi": b["c_hi"], "i": i,
                         **{k: b[k][i] for k in ("tv", "tv_se", "kl_q", "pinsker_per_prompt",
                                                 "sqrt_kl_half")}})
    df = pd.DataFrame(rows)

    # dO and SE from the pre-registered summary; KL_Q must agree with the summary's.
    kl_diff = 0.0
    for phi in ("em", "rb"):
        r = s["phi"][phi]
        dO = np.full(len(df), np.nan)
        se = np.full(len(df), np.nan)
        for j, row in df.iterrows():
            if row["kind"] == "t":
                e = r["curves"][f"{row['c']:g}"]["edges"]
                k = e["t_lo"].index(row["t"])
                dO[j], se[j] = e["dO"][k], np.sqrt(e["var_dO"][k])
                kl_ref = e["kl_q"][k]
            else:
                ce = r["prop4_c_edges"]["edges"]
                k = next(m for m, (t, lo) in enumerate(zip(ce["t"], ce["c_lo"]))
                         if t == row["t"] and float(lo) == row["c"])
                dO[j], se[j] = ce["dO"][k], ce["se"][k]
                kl_ref = ce["kl_q"][k]
            kl_diff = max(kl_diff, abs(kl_ref - row["kl_q"]))
        df[f"dO_{phi}"], df[f"se_{phi}"] = dO, se
        df[f"ok_{phi}"] = np.abs(dO) <= df["tv"] + 2 * se
        df[f"slack_{phi}"] = df["tv"] + 2 * se - np.abs(dO)
    if kl_diff > 1e-9:
        print(f"STOP: KL_Q recomputed from the node files differs from summary.json by {kl_diff:g}")
        return 3

    with np.errstate(divide="ignore", invalid="ignore"):
        df["ratio_tv_bound"] = np.where(df["sqrt_kl_half"] > 0, df["tv"] / df["sqrt_kl_half"], np.nan)
        df["ratio_pinsker"] = np.where(df["pinsker_per_prompt"] > 0,
                                       df["tv"] / df["pinsker_per_prompt"], np.nan)
        df["ratio_jensen"] = np.where(df["sqrt_kl_half"] > 0,
                                      df["pinsker_per_prompt"] / df["sqrt_kl_half"], np.nan)
        df["ratio_dO_tv_em"] = np.where(df["tv"] > 0, np.abs(df["dO_em"]) / df["tv"], np.nan)

    def q(x) -> dict:
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return {"n": int(x.size), **dict(zip(("min", "q10", "median", "q90", "max"),
                                             np.quantile(x, [0, 0.1, 0.5, 0.9, 1]).tolist()))}

    summ = {}
    for kind in ("t", "c", "all"):
        d = df if kind == "all" else df[df["kind"] == kind]
        summ[kind] = {
            "n_edges": int(len(d)),
            "a_violations_em": int((~d["ok_em"]).sum()), "a_violations_rb": int((~d["ok_rb"]).sum()),
            "a_min_slack_em": float(d["slack_em"].min()), "a_min_slack_rb": float(d["slack_rb"].min()),
            "n_tv_zero": int((d["tv"] == 0).sum()), "n_kl_zero": int((d["kl_q"] <= 0).sum()),
            "b_ratio_tv_bound": q(d["ratio_tv_bound"]), "b_ratio_pinsker": q(d["ratio_pinsker"]),
            "b_ratio_jensen": q(d["ratio_jensen"]),
            "max_abs_dO_over_tv_em": q(d["ratio_dO_tv_em"])["max"],
        }
    c5 = df[(df["kind"] == "t") & (df["c"] == 5.0)].sort_values("t")
    path_c5 = {k: c5[col].tolist() for k, col in (
        ("t_lo", "t"), ("t_hi", "t_hi"), ("dO_em", "dO_em"), ("se_em", "se_em"), ("tv", "tv"),
        ("tv_se", "tv_se"), ("ratio_dO_tv_em", "ratio_dO_tv_em"),
        ("ratio_tv_bound", "ratio_tv_bound"))}
    win = c5[c5["t"] >= analysis.E4_LOCATOR_MIN_T]
    best = win.loc[win["ratio_dO_tv_em"].idxmax()]
    out = {
        "label": LABEL,
        "definition": "TV-hat = mean over the 8 prompts of the mean over that prompt's 32 samples "
                      "(from the left/lower node) of (1 - exp(-r))_+, r = naive_tn or naive_cn = "
                      "log p_self(y) - log p_neighbour(y) (sequence level). Unbiased for "
                      "E_x TV(p(.|x), p'(.|x)). SE: within-prompt (decision 2's rule). dO, SE(dO) "
                      "and KL_Q from data/e4/summary.json (pre-registered).",
        "checks": {"kl_q_max_abs_diff_vs_summary": kl_diff, "naive_missing": []},
        "summary": summ,
        "c5_t_path": path_c5,
        "c5_max_abs_dO_over_tv_window": {"t_lo": int(best["t"]), "t_hi": int(best["t_hi"]),
                                         "ratio": float(best["ratio_dO_tv_em"]),
                                         "dO": float(best["dO_em"]), "tv": float(best["tv"])},
        "edges": df.drop(columns=["i"]).to_dict("list"),
    }
    p = REPO_ROOT / "data" / "e4" / "tv_check.json"
    p.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                 encoding="utf-8")
    print(f"wrote {p}")
    print(json.dumps({"checks": out["checks"], "summary": summ,
                      "c5_max": out["c5_max_abs_dO_over_tv_window"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
