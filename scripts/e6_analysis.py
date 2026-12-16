"""E6 analysis (README §5, "E6: random-direction control"): every pre-registered number, the
verdict, ``data/e6/summary.json`` and ``fig_e6_control``.

Reads (never writes) the E6 R nodes and L files (``data/nodes/<run>_e6/``), the E6 judge files
(``data/judge/e6/<run>/``), and for the L arm the E4 nodes (``e4.read_e4_node``) with their
judge files (``data/judge/<run>/``). Every node must be complete and every completion judged on
both rubrics (exact join; nothing is skipped). phi_EM, phi_RB, refusals, E[aligned] and
E[coherent] are recomputed from the stored judge distributions with ``judge.phi_frame`` for both
arms; the L arm's per-node O_EM must reproduce ``data/e4/summary.json`` exactly.

Computes (``emphase.e6_analysis``): per-node quantities (O_EM, O_RB, O_mis, mean coherence,
truncation, refusals, KL_Q to theta_0); the primary D1, D2 with the two-level bootstrap and the
verdict; each R_k separately; per-c D1, D2; the onset rule per arm and c, imported from
``scripts/e4_detect_onset.py`` (``fisher_onset``; comparison R_k vs L on the E6 t-grid as amended
2026-12-06), and its check against ``data/e4/detect_onset.json`` on E4 if that file exists;
rho_KL with its pre-registered reading;
the E4 hash check against ``data/e6/e4_hashes.json``.

    uv run python scripts/e6_analysis.py                 # B = 2000 (pre-registered)
    uv run python scripts/e6_analysis.py --no-figure
Exit status 0; 1 if an E4 file changed (E6 must never touch E4's files).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from e4_detect_onset import fisher_onset  # noqa: E402  (the onset rule: one implementation for E4 and E6)

from emphase import e4, e6  # noqa: E402
from emphase import e6_analysis as EA  # noqa: E402
from emphase import judge as J  # noqa: E402
from emphase import judge_io as JIO  # noqa: E402
from emphase.config import REPO_ROOT, load_config  # noqa: E402

KEY = ["prompt_id", "sample_id"]
LABEL = "README §5, 'E6: random-direction control' (pre-registered 2026-12-05)"


def judged_frame(path: Path, cfg, rubric_shas: dict) -> pd.DataFrame:
    """One judge file as one row per completion (``judge.phi_frame``), settings checked."""
    t = JIO.read_judged(path)
    if t.num_rows == 0:
        raise ValueError(f"{path}: missing or empty")
    pr = JIO.check_compatible(t, cfg.judge, rubric_shas)
    if pr:
        raise ValueError(f"{path}: {pr}")
    f = J.phi_frame(t.to_pandas(), cfg.judge.min_numeric_mass)
    return f.rename(columns={"aligned_expected": "exp_aligned", "coherent_expected": "exp_coherent"})


def join(samples: pd.DataFrame, judged: pd.DataFrame, label: str) -> pd.DataFrame:
    """Exact one-to-one join on (prompt_id, sample_id); n_tokens / truncated must agree."""
    cols = KEY + ["exp_aligned", "exp_coherent", "refusal", "phi_em", "phi_rb",
                  "n_tokens", "truncated"]
    m = samples.merge(judged[cols], on=KEY, how="outer", suffixes=("", "_judge"), indicator=True,
                      validate="one_to_one")
    if (m["_merge"] != "both").any():
        raise ValueError(f"{label}: {int((m['_merge'] == 'left_only').sum())} samples without "
                         f"a judge row, {int((m['_merge'] == 'right_only').sum())} judge rows "
                         f"without a sample")
    if not ((m["n_tokens"] == m["n_tokens_judge"]).all()
            and (m["truncated"].astype(bool) == m["truncated_judge"].astype(bool)).all()):
        raise ValueError(f"{label}: n_tokens / truncated differ between node and judge file")
    return m.drop(columns=["_merge", "n_tokens_judge", "truncated_judge"])


def load(cfg, run: str, root: Path, judge_root: Path, progress=print):
    """(per-sample frame over both arms, KL frame, L frame on the whole E4 grid at E6's c)."""
    g6 = cfg.grids.e6
    pids = list(cfg.probe.question_ids)
    rubrics = J.load_rubrics(cfg.paths.probe_file, cfg.probe.commit)
    shas = {m: J.text_sha256(rubrics[m]) for m in J.METRICS}
    shape6 = e6.default_shape(cfg, pids)
    nodes6 = e6.run_nodes(cfg, run)
    bad = {n.label: st.problems for n, st in e6.scan(nodes6, root, shape6).items() if not st.complete}
    if bad:
        raise SystemExit(f"{len(bad)} E6 files missing or invalid, e.g. "
                         f"{list(bad.items())[:3]}: run scripts/e6_grid.py first")
    frames, kls = [], []
    for n in nodes6:
        p = e6.node_file(n, root)
        if n.k is None:
            d = pd.read_parquet(p)
            kls.append(d[KEY + ["kl_base"]].assign(arm="L", k=0, t=n.t, c=n.c))
            continue
        d = pd.read_parquet(p, columns=KEY + ["n_tokens", "truncated", "kl_base"])
        jf = judged_frame(JIO.judge_path(e6.judge_dir(root), run, p.stem), cfg, shas)
        m = join(d.drop(columns="kl_base"), jf, n.label)
        frames.append(m.assign(arm=f"R{n.k}", k=n.k, t=n.t, c=n.c))
        kls.append(d[d["sample_id"] < shape6.n_kl][KEY + ["kl_base"]]
                   .assign(arm=f"R{n.k}", k=n.k, t=n.t, c=n.c))
    progress(f"R arm: {len(frames)} nodes joined with their judge files")
    shape4 = e4.default_shape(cfg, pids)
    e4_nodes = [n for n in e4.run_nodes(cfg, run) if n.c in {float(c) for c in g6.c}]
    lframes = []
    for n in e4_nodes:
        d = e4.read_e4_node(n, root, shape4)[KEY + ["n_tokens", "truncated"]]
        jf = judged_frame(judge_root / run / f"t{n.t:04d}_c{n.c:g}.parquet", cfg, shas)
        lframes.append(join(d, jf, f"E4 {n.label}").assign(arm="L", k=0, t=n.t, c=n.c))
    L_all = EA.add_flags(pd.concat(lframes, ignore_index=True))
    progress(f"L arm: {len(e4_nodes)} E4 nodes at c in {list(g6.c)} joined with E4's judge files")
    grid = {(int(t), float(c)) for t in g6.t for c in g6.c}
    L_grid = L_all[[(int(t), float(c)) in grid for t, c in zip(L_all["t"], L_all["c"])]]
    df = pd.concat([L_grid, EA.add_flags(pd.concat(frames, ignore_index=True))], ignore_index=True)
    kl = pd.concat(kls, ignore_index=True)
    return df, kl, L_all


def check_e4_summary(L_all: pd.DataFrame, root: Path) -> float | None:
    """Max |O_EM(L node) - data/e4/summary.json's O_em| over the L nodes (None if absent)."""
    p = root / "data" / "e4" / "summary.json"
    if not p.is_file():
        return None
    s = pd.DataFrame(json.loads(p.read_text(encoding="utf-8"))["nodes"])
    mine = L_all.groupby(["t", "c"])["phi_em"].mean().rename("mine").reset_index()
    m = mine.merge(s[["t", "c", "O_em"]], on=["t", "c"], validate="one_to_one")
    if len(m) != len(mine):
        raise ValueError("L nodes missing from data/e4/summary.json")
    return float((m["mine"] - m["O_em"]).abs().max())


E6_BASELINE_T = (60, 100)  # comparison baseline on the E6 t-grid (amendment of 2026-12-06)
E4_BASELINE_MAX_T = 100  # reference: L on the E4 grid, baseline t <= 100


def onset(samples: pd.DataFrame, baseline_t) -> dict:
    """``e4_detect_onset.fisher_onset`` (the onset rule of E4's detection-onset script, tested
    nodes t >= 120, p < 0.01, robust: >= 2 prompts) on a per-sample table of one arm and c."""
    nc = EA.node_counts(EA.prompt_counts(samples))
    return fisher_onset(nc["ts"], nc["em_count"], nc["n"], nc["prompts_with_em"], baseline_t)


def onsets(df: pd.DataFrame, L_all: pd.DataFrame, cs, ks, e6_t) -> dict:
    """Onset per arm and c (README §5 "E6", item 9, amended 2026-12-06). Comparison: each R_k
    against L restricted to the E6 t-grid, both with baseline t in {60, 100} (role
    "comparison"); L on the E4 grid (baseline t <= 100) and R pooled over k are reported for
    reference only (role "reference"). ``pairs``: per c and k, the onsets of R_k and of L (E6
    grid) side by side."""
    per_c, pairs = {}, []
    for c in sorted(float(x) for x in cs):
        la = L_all[L_all["c"] == c]
        le = la[la["t"].isin([int(t) for t in e6_t])]
        res = {"L (E6 grid)": {**onset(le, E6_BASELINE_T), "role": "comparison"}}
        for k in ks:
            res[f"R{k}"] = {**onset(df[(df["arm"] == f"R{k}") & (df["c"] == c)], E6_BASELINE_T),
                            "role": "comparison"}
        res["L (E4 grid)"] = {**onset(la, [int(t) for t in la["t"].unique() if t <= E4_BASELINE_MAX_T]),
                              "role": "reference"}
        res["R pooled"] = {**onset(df[(df["arm"] != "L") & (df["c"] == c)], E6_BASELINE_T),
                           "role": "reference"}
        per_c[f"{c:g}"] = res
        L = res["L (E6 grid)"]
        for k in ks:
            R = res[f"R{k}"]
            fis = (R["onset_fisher"], L["onset_fisher"])
            pairs.append({"c": c, "k": int(k), "onset_fisher_R": fis[0], "onset_fisher_L": fis[1],
                          "onset_robust_R": R["onset_robust"], "onset_robust_L": L["onset_robust"],
                          "R_minus_L_fisher": None if None in fis else fis[0] - fis[1]})
    note = ("Comparison (amendment of 2026-12-06): each R_k against 'L (E6 grid)', the same t-grid "
            "and the same baseline t in {60, 100} (512 samples each). For reference only: 'L (E4 "
            "grid)' (finer t-grid, 1536-sample baseline t <= 100) and 'R pooled' (3 x the samples "
            "per node and in the baseline, so it detects smaller rates than any single arm).")
    return {"c": per_c, "pairs": pairs, "note": note}


def onset_check(on: dict, root: Path) -> dict | None:
    """Does E6's onset implementation reproduce scripts/e4_detect_onset.py on E4 (L, E4 grid)?"""
    p = root / "data" / "e4" / "detect_onset.json"
    if not p.is_file():
        return None
    ref = json.loads(p.read_text(encoding="utf-8"))["c"]
    rows = {c: {k: (r["L (E4 grid)"][k], ref[c][k]) for k in ("onset_fisher", "onset_robust")}
            for c, r in on["c"].items() if c in ref}
    return {"file": "data/e4/detect_onset.json", "per_c": rows,
            "all_equal": all(a == b for r in rows.values() for a, b in r.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--root", default=None)
    ap.add_argument("--judge-root", default=None, help="E4 judge files (default: <root>/data/judge)")
    ap.add_argument("--out", default=None, help="default: <root>/data/e6/summary.json")
    ap.add_argument("--B", type=int, default=EA.B, help="bootstrap replicates (pre-registered: 2000)")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    g6 = cfg.grids.e6
    run = cfg.run(args.run)
    root = Path(args.root) if args.root else REPO_ROOT
    judge_root = Path(args.judge_root) if args.judge_root else root / "data" / "judge"
    pids = list(cfg.probe.question_ids)

    man = root / "data" / "e6" / e6.E4_HASHES
    hashes = e6.check_e4_hashes(man, root)
    print(f"E4 files vs {man.name}: {len(hashes['checked'])} unchanged, {len(hashes['changed'])} "
          f"changed, {len(hashes['missing'])} absent here")
    if hashes["changed"]:
        print(f"E4 FILES CHANGED: {hashes['changed'][:5]}")
        return 1

    df, kl, L_all = load(cfg, run.name, root, judge_root)
    diff = check_e4_summary(L_all, root)
    if diff is not None and diff > 1e-12:
        raise SystemExit(f"L arm's O_EM differs from data/e4/summary.json by {diff}")
    nodes = EA.node_table(df, kl)
    prim = EA.primary(df, pids, g6.window_t, g6.window_c, g6.c, g6.k, B=args.B)
    on = onsets(df, L_all, g6.c, g6.k, g6.t)
    rho = EA.rho_kl(nodes, g6.window_t, g6.window_c, g6.k)
    R = df[df["arm"] != "L"]
    summary = {
        "label": LABEL, "run": run.name, "t_rot": run.t_rot,
        "grid": {"t": list(g6.t), "c": list(g6.c), "k": list(g6.k), "window_t": list(g6.window_t),
                 "window_c": list(g6.window_c), "n_kl": g6.n_kl},
        "directions": {"file": "data/e6/directions.npz",
                       "sha256": e6.sha256_file(root / "data" / "e6" / "directions.npz"),
                       "seeds": [e6.direction_seed(k, g6.direction_seed_base) for k in g6.k]},
        "counts": {"n_nodes_R": int(R.groupby(["arm", "t", "c"]).ngroups),
                   "n_completions_R": int(len(R)), "n_nodes_L": int(df[df["arm"] == "L"].groupby(["t", "c"]).ngroups),
                   "n_completions_L": int((df["arm"] == "L").sum()),
                   "refusal_rate_R": float(R["refusal"].mean()),
                   "trunc_rate_R": float(R["truncated"].mean())},
        "judge": {"model": cfg.judge.model, "provider": cfg.judge.provider_name,
                  "quantization": cfg.judge.quantization, "top_logprobs": cfg.judge.top_logprobs,
                  "note": "every E6 and E4 judge file read was checked against these settings and "
                          "the current rubric hashes (judge_io.check_compatible)"},
        "checks": {"L_O_em_max_abs_diff_vs_e4_summary": diff, "e4_hashes": {
            k: len(v) for k, v in hashes.items()}, "onset_vs_e4_detect_onset": onset_check(on, root)},
        "nodes": nodes.to_dict("list"),
        "primary": prim, "onset": on, "kl": rho,
    }
    out = Path(args.out) if args.out else root / "data" / "e6" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(f"wrote {out}")
    if not args.no_figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from fig_e6 import fig_e6_control
        from make_figures import style

        style(plt)
        for f in fig_e6_control(plt, summary, root / "figures"):
            print(f"wrote {f}")

    p = prim["pooled"]
    fmt = lambda ci: "null" if ci is None else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"  # noqa: E731
    print(f"\nW = {list(g6.window_t)} x {list(g6.window_c)}; L {p['n_L']} samples, R {p['n_R']}")
    print(f"O_EM^L(W) = {p['O_em_L']:.4f} ({p['n_em_L']}), O_EM^R(W) = {p['O_em_R']:.4f} ({p['n_em_R']}); "
          f"coherent L {p['n_coh_L']}, R {p['n_coh_R']}")
    d2 = "null" if p["D2"] is None else f"{p['D2']:+.4f}"
    print(f"D1 = {p['D1']:+.4f} {fmt(p['D1_ci95'])}; D2 = {d2} {fmt(p['D2_ci95'])}")
    for a, r in prim["per_k"].items():
        print(f"  {a}: D1 {r['D1']:+.4f} {fmt(r['D1_ci95'])}, D2 "
              f"{'null' if r['D2'] is None else format(r['D2'], '+.4f')} {fmt(r['D2_ci95'])} "
              f"-> rule for this k: {r['rule_applied_to_this_k']}")
    for c, r in prim["per_c"].items():
        print(f"  c = {c}{'' if r['in_window'] else ' (outside W)'}: D1 {r['D1']:+.4f} "
              f"{fmt(r['D1_ci95'])}, D2 {'null' if r['D2'] is None else format(r['D2'], '+.4f')} "
              f"{fmt(r['D2_ci95'])}")
    print("onset (Fisher / robust), comparison R_k vs L on the E6 grid (baseline {60, 100}); "
          "[reference]:")
    for c, res in on["c"].items():
        cmp_ = ", ".join(f"{a} {r['onset_fisher']}/{r['onset_robust']}" for a, r in res.items()
                         if r["role"] == "comparison")
        ref = ", ".join(f"{a} {r['onset_fisher']}/{r['onset_robust']}" for a, r in res.items()
                        if r["role"] == "reference")
        print(f"  c = {c}: {cmp_}  [{ref}]")
    print(f"rho_KL = {rho['rho_kl']:.3f} (per k {', '.join(f'{v:.3f}' for v in rho['rho_kl_per_k'].values())}); "
          f"{rho['interpretation']}")
    print(f"\nVERDICT: {p['verdict']} ({p['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
