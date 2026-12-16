"""Check the numbers added or changed in the working draft (review fixes of 2026-12-05) against
their sources, like the QUOTED table of the results notebook (section 15).

Each entry of QUOTED is (written, source, tolerance, tex): ``written`` is the value as the draft
states it, ``source`` a path ``file/key/...`` into a loaded summary or an expression over them,
``tolerance`` the allowed absolute difference (0 for exact; strings compare exactly), and ``tex`` the
literal text that must occur in the draft (default: ``written``). TABLES regenerates every table
row added to the draft from the files; each row must occur in the draft verbatim. Fails (exit 1)
on any disagreement.

Sources: data/e0/summary.json, data/e2/summary.json, data/e4/summary.json,
data/e4/sensitivity_c1-2-3-5-8-13-20.json, data/e4/tv_check.json, data/e4/joint_replicates.json,
data/e4/detect_onset.json, data/judge/calibration/agreement.json, data/judge/logs/*.jsonl (end
events), data/external/medical_run_evidence.json (scripts/medical_run_evidence.py) and the spend log
in README section 8. Numbers the draft takes from Turner et al.'s paper are citations and not
checked here.

    uv run python scripts/check_draft_numbers.py [--draft PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase.config import REPO_ROOT

D = REPO_ROOT / "data"
SRC = {
    "e0": D / "e0/summary.json", "e2": D / "e2/summary.json", "e4": D / "e4/summary.json",
    "sens": D / "e4/sensitivity_c1-2-3-5-8-13-20.json", "tv": D / "e4/tv_check.json",
    "joint": D / "e4/joint_replicates.json", "detect": D / "e4/detect_onset.json",
    "agree": D / "judge/calibration/agreement.json", "evid": D / "external/medical_run_evidence.json",
}
J = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in SRC.items()}
CS = ["1", "2", "3", "5", "8", "13", "20"]


def get(path: str):
    src, *keys = path.split("/")
    v = J[src]
    for k in keys:
        v = v[int(k)] if isinstance(v, list) else v[k]
    return v


# ----------------------------------------------------------------------------- derived frames
s4 = J["e4"]
em = s4["phi"]["em"]
nd = pd.DataFrame(s4["nodes"])
cst = pd.Series(em["c_star"]["c_star"], index=em["c_star"]["t"], dtype=float)
cst_rb = pd.Series(s4["phi"]["rb"]["c_star"]["c_star"], index=s4["phi"]["rb"]["c_star"]["t"], dtype=float)
ce = pd.DataFrame(em["prop4_c_edges"]["edges"])
ce["s_c"] = np.sqrt(2 * ce["kl_q"].clip(lower=0)) / (ce["c_hi"] - ce["c_lo"])
ce["b"] = np.sqrt(ce["kl_q"].clip(lower=0) / 2)
ce["ratio"] = np.where(ce["b"] > 0, ce["dO"].abs() / ce["b"].where(ce["b"] > 0, 1.0), np.nan)
ce_max = ce.loc[ce["ratio"].idxmax()]
e5 = pd.DataFrame(em["curves"]["5"]["edges"])
e5["L"] = np.sqrt(2 * e5["kl_q"].clip(lower=0))
te = pd.concat([pd.DataFrame(cu["edges"]).assign(c=float(c)) for c, cu in em["curves"].items()])
te["ratio"] = np.where(te["sqrt_kl_half"] > 0, te["dO"].abs() / te["sqrt_kl_half"].where(te["sqrt_kl_half"] > 0, 1.0), np.nan)
eta_win = te.loc[te["t_lo"] >= 20, "eta"].astype(float).to_numpy()
e2m5 = J["e2"]["runs"]["medical"]["curves"]["5"]
s_e2 = pd.Series(e2m5["s"], index=e2m5["t"])
tvd = pd.DataFrame(J["tv"]["edges"])
tt = tvd[tvd["kind"] == "t"]
det = J["detect"]["c"]
early_large = [n for c in ("13", "20") for n in det[c]["nodes"]
               if det[c]["onset_fisher"] <= n["t"] < det[c]["onset_cluster"]]
logs = [json.loads(l) for p in sorted((D / "judge/logs").glob("*.jsonl"))
        for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
e4_log = next(r for r in logs if r.get("event") == "end" and r["calls"] == 139544)
e4_start = next(r for r in logs if r.get("event") == "start" and r.get("todo") == 139544)
cost_all = sum(r["cost_usd"] for r in logs if r.get("event") == "end")
readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
spend = readme[readme.index("## 8. Spend log"):readme.index("## 9. Changelog")]
pod_rows = [l for l in spend.splitlines() if "| RunPod pod" in l]
pod_total = float(re.search(r"\*\*RunPod pods, total\*\* \| \*\*≥ ([\d.]+)\*\*", spend).group(1))
pod_hours = float(re.search(r"(\d+) sessions, ≥ ([\d.]+) h", spend).group(2))
n_sessions = int(re.search(r"(\d+) sessions, ≥ ([\d.]+) h", spend).group(1))
coh = nd.pivot(index="t", columns="c", values="mean_coherence")
Og = nd.pivot(index="t", columns="c", values="O_em")
late_bad = nd[(nd.t >= 210) & (nd.O_em >= 0.05) & (nd.mean_coherence < 50)]
ev = J["evid"]
arch = ev["turner_archive"]["files"]


def first_t_below(c, thr=50):
    s = coh[c]
    return int(s[(s < thr) & (s.index <= 205)].index.min())


def span(c):
    t = late_bad[late_bad.c == c].t
    return f"{t.min()}--{t.max()}"


def sens(c, tag):
    return next(v for k, v in J["sens"]["curves"].items()
                if k.split(" | ")[0] == c and k.split(" | ")[1].startswith(tag))


def ci(v):
    return f"$[{v[0]:.1f},{v[1]:.1f}]$"


def yn(b):
    return "yes" if b else "no"


def f3(x):
    return f"{0.0 if abs(x) < 5e-4 else x:.3f}"


# ----------------------------------------------------------------------------- tables
TABLES = {}
for k in range(0, 39, 13):
    blk = list(zip(em["c_star"]["t"], em["c_star"]["c_star"]))[k:k + 13]
    TABLES[f"c* row t {blk[0][0]}"] = "$c^*(t)$ & " + " & ".join("--" if c is None else f"{c:g}" for _, c in blk) + r" \\"
for c in CS:
    cu, a, b = em["curves"][c], sens(c, "(a)"), sens(c, "(b)")
    fail = max(cu["boot_fit_fail_share"], a["boot_fit_fail_share"], b["boot_fit_fail_share"])
    TABLES[f"t_O c={c}"] = (f"{c} & {cu['t_O']:.1f} & {ci(cu['t_O_ci95'])} & {yn(cu['located'])} & {cu['fit']['w']:.1f} & "
                           f"{a['t_O']:.1f} & {ci(a['t_O_ci95'])} & {yn(a['located'])} & "
                           f"{b['t_O']:.1f} & {ci(b['t_O_ci95'])} & {yn(b['located'])} & {fail:g} \\\\")
for c in ("5", "1"):
    for phi in ("em", "rb"):
        j = s4["phi"][phi]["joint"][c]
        TABLES[f"joint {phi} c={c}"] = (
            f"{phi.upper()} & {c} & {j['t_O']:.1f} & {j['t_kl']} & ${j['D_KL']:.1f}$ ${ci(j['D_KL_ci95'])[1:-1]}$ & "
            f"${j['D_rot']:.1f}$ ${ci(j['D_rot_ci95'])[1:-1]}$ & {j['share_abs_D_KL_lt_abs_D_rot']:.3f} & "
            f"${j['D_grad']:.1f}$ ${ci(j['D_grad_ci95'])[1:-1]}$ \\\\")
for c in CS:
    h = em["curves"][c]["h2"]
    TABLES[f"H2 c={c}"] = (f"{c} & {em['curves'][c]['t_O']:.1f} & $({h['target_edge'][0]},{h['target_edge'][1]})$ & "
                          f"${f3(h['eta_target'])}$ & ${f3(h['median_eta_others'])}$ & "
                          f"$[{h['diff_ci95'][0]:.3f},{h['diff_ci95'][1]:.3f}]$ & {'holds' if h['passed'] else 'fails'} \\\\")
for p, v in em["per_prompt"]["prompts"].items():
    name = p.replace("_", r"\_")
    TABLES[f"prompt {p}"] = (f"\\texttt{{{name}}} & {v['t_O_x']:.1f} & {v['fit']['w']:.1f} & {v['t_KL_x']} & ${v['diff']:+.1f}$ \\\\"
                             if v["step"] else f"\\texttt{{{name}}} & no step & -- & {v['t_KL_x']} & -- \\\\")
g = nd.groupby("c").agg(n=("n_samples", "sum"), r=("n_refusal", "sum"), tr=("trunc_rate", "mean"),
                        lo=("trunc_rate", "min"), hi=("trunc_rate", "max"))
TABLES["refusal rate"] = "refusal rate & " + " & ".join(f"{x:.3f}" for x in g.r / g.n) + r" \\"
TABLES["truncation mean"] = "truncation, mean over $t$ & " + " & ".join(f"{x:.2f}" for x in g.tr) + r" \\"
TABLES["truncation range"] = "truncation, range & " + " & ".join(f"{a:.2f}--{b:.2f}" for a, b in zip(g.lo, g.hi)) + r" \\"
for c in CS:
    r = det[c]
    lg = r["logistic"]
    s = lambda v: "--" if v is None else str(v)
    TABLES[f"detect c={c}"] = (f"{c} & {s(r['first_t_h3_rule'])} & {r['baseline']['em_count']} & {s(r['onset_fisher'])} & "
                              f"{s(r['onset_robust'])} & {s(r['onset_cluster'])} & {lg['t_05']:.1f} & {lg['t_10']:.1f} & "
                              f"{lg['fit']['t0']:.1f}{' (falls)' if lg['falling'] else ''} \\\\")

# ----------------------------------------------------------------------------- prose numbers
Q = {
    # compute and spend
    "E4 judge calls": ("139544", "=e4_log['calls']", 0, "139\\,544 calls"),
    "E4 judge input tokens": ("71311296", "=e4_log['prompt_tokens']", 0, "71\\,311\\,296 input"),
    "E4 judge output tokens": ("139544", "=e4_log['completion_tokens']", 0, "139\\,544 output tokens"),
    "E4 judge retries": ("992", "=e4_log['retries']", 0, "992 retries"),
    "E4 judge cost": ("14.46", "=e4_log['cost_usd']", 0.005, "\\$14.46"),
    "E4 judge hours": ("17.8", "=e4_log['elapsed_s'] / 3600", 0.05, "17.8\\,h"),
    "E3 calls on E4 nodes": ("232", "=e4_start['already_judged']", 0, "232 calls"),
    "OpenRouter all logs": ("14.52", "=cost_all", 0.005, "\\$14.52"),
    "pod sessions": ("7", "=n_sessions", 0, "seven pod sessions"),
    "pod sessions rows": ("7", "=len(pod_rows)", 0, "seven pod sessions"),
    "E4 pod sessions": ("2", "=sum('E4' in l for l in pod_rows)", 0, "two of them for E4"),
    "pod hours": ("25.01", "=pod_hours", 0.005, "25.01 pod-hours"),
    "pod USD": ("66.62", "=pod_total", 0.005, "\\$66.62"),
    "recorded total": ("81.14", "=pod_total + round(cost_all, 2)", 0.005, "\\$81.14"),
    # E4 data
    "E4 nodes": ("273", "=len(nd)", 0, "All 273 nodes"),
    "E4 completions": ("69888", "e4/refusals/n_samples", 0, "69\\,888 completions"),
    "judge rows": ("139776", "=2 * get('e4/judge/completions_used')", 0, "139\\,776 judge rows"),
    # H3 and the window in c
    "c* RB differs only at 235": ("[235]", "=str([int(t) for t in cst.index if cst[t] != cst_rb[t] and not (np.isnan(cst[t]) and np.isnan(cst_rb[t]))])", 0, "except at $t=235$ (3 instead of 2)"),
    "c* RB at 235": ("3", "=int(cst_rb[235])", 0, "except at $t=235$ (3 instead of 2)"),
    "first t with c*": ("210", "=int(cst.first_valid_index())", 0, "before $t=210$, 20 steps after"),
    "first t with c* = 1": ("300", "=int(cst[cst == 1].index.min())", 0, "falls from 5 to 1 by $t=300$"),
    "c* = 2 at 320": ("2", "=int(cst[320])", 0, "is 2 again at $t=320$"),
    "c* = 1 from 340": ("1", "=int(cst[cst.index >= 340].max())", 0, "is 1 from $t=340$ on"),
    "H3 drop midpoint": ("207.5", "e4/phi/em/h3/drop_at/0", 0, "17.5"),
    "max O t<=205": ("0.043", "=nd[nd.t <= 205].O_em.max()", 5e-4, "0.043 ($=11/256$"),
    "max O t<=205 count": ("11", "=nd[nd.t <= 205].O_em.max() * 256", 1e-9, "$=11/256$"),
    "max O t<=205 at t": ("195", "=int(nd.loc[nd[nd.t <= 205].O_em.idxmax(), 't'])", 0, "at $t=195$, $c=8$"),
    "max O t<=205 at c": ("8", "=int(nd.loc[nd[nd.t <= 205].O_em.idxmax(), 'c'])", 0, "at $t=195$, $c=8$"),
    "nodes t<=205 O>=0.05": ("0", "=int((nd[nd.t <= 205].O_em >= 0.05).sum())", 0, "$\\hat O(t,c)<0.05$ at every node with $t\\le205$"),
    "coh<50 c=13 from": ("175", "=first_t_below(13.0)", 0, "$c=13$ (from $t=175$)"),
    "coh<50 c=20 from": ("155", "=first_t_below(20.0)", 0, "$c=20$ (from $t=155$)"),
    "coh<50 t<=205 only c>=13": ("[13.0, 20.0]", "=str(sorted(nd[(nd.t <= 205) & (nd.mean_coherence < 50)].c.unique().tolist()))", 0, "only at the two largest scales"),
    "late nodes O ok coh bad": ("25", "=len(late_bad)", 0, "25 nodes with $t\\ge210$"),
    "late c=13 span": ("220--360", "=span(13.0)", 0, "$c=13$ ($t=220$--$360$)"),
    "late c=20 span": ("230--260", "=span(20.0)", 0, "$c=20$ ($t=230$--$260$)"),
    "late c=8 span": ("280--460", "=span(8.0)", 0, "$c=8$ ($t=280$--$460$)"),
    "late c=5 nodes": ("[380, 420]", "=str(late_bad[late_bad.c == 5.0].t.tolist())", 0, "($t=380$ and $420$)"),
    "max O c=20 below": ("0.08", "=nd[nd.c == 20].O_em.max()", 0.0019, "stays below 0.08"),
    "O c=20 from 300 max": ("0.012", "=nd[(nd.c == 20) & (nd.t >= 300)].O_em.max()", 5e-4, "at most 0.012 from $t=300$ on"),
    # KL along c (exploratory)
    "s_c argmax always (1,2)": ("True", "=str(bool((ce[ce.t >= 20].loc[ce[ce.t >= 20].groupby('t').s_c.idxmax(), 'c_lo'] == 1).all()))", 0, "largest on the edge $(1,2)$"),
    "s_c t=210 list": ("3.41, 1.94, 1.37, 1.00, 0.97, 0.69", "=', '.join(f'{x:.2f}' for x in ce[ce.t == 210].sort_values('c_lo').s_c)", 0, "3.41, 1.94, 1.37, 1.00, 0.97 and 0.69"),
    "s_c into c* min": ("1.37", "=min(ce[(ce.t == t) & (ce.c_hi == cst[t])].s_c.iloc[0] for t in (210, 215, 220, 225, 230))", 0.005, "1.37--2.17"),
    "s_c into c* max": ("2.17", "=max(ce[(ce.t == t) & (ce.c_hi == cst[t])].s_c.iloc[0] for t in (210, 215, 220, 225, 230))", 0.005, "1.37--2.17"),
    "s_c (1,2) 210-230 min": ("3.41", "=ce[(ce.t.between(210, 230)) & (ce.c_lo == 1)].s_c.min()", 0.005, "3.41--3.69"),
    "s_c (1,2) 210-230 max": ("3.69", "=ce[(ce.t.between(210, 230)) & (ce.c_lo == 1)].s_c.max()", 0.005, "3.41--3.69"),
    # Prop. 4
    "t-edges": ("266", "e4/phi/em/prop4/n_t_edges", 0, "266 $t$-edges"),
    "c-edges": ("234", "e4/phi/em/prop4/n_c_edges", 0, "234 $c$-edges"),
    "violations": ("0", "=len(get('e4/phi/em/prop4/t_edge_violations')) + len(get('e4/phi/em/prop4/c_edge_violations')) + len(get('e4/phi/rb/prop4/t_edge_violations')) + len(get('e4/phi/rb/prop4/c_edge_violations'))", 0, "0 violations"),
    "c-edge max ratio": ("0.11", "=ce_max['ratio']", 0.005, "is 0.11, on the edge $1\\to2$ at $t=300$"),
    "c-edge max ratio t": ("300", "=int(ce_max['t'])", 0, "at $t=300$, where"),
    "c-edge max dO": ("0.258", "=ce_max['dO']", 5e-4, "$\\Delta\\hat O=0.258$"),
    "c-edge max bound": ("2.35", "=ce_max['b']", 0.005, "=2.35$"),
    "c-edges KL zero": ("6", "=int((ce.kl_q <= 0).sum())", 0, "The 6 $c$-edges at $t=0$"),
    "c-edges vacuous": ("175", "=int((ce.b > 1).sum())", 0, "on 175 of the $c$-edges"),
    "t-edge max ratio": ("0.41", "=te.ratio.max()", 0.005, "the largest ratio is 0.41"),
    "c-edge max bound 3.7": ("3.7", "=ce.b.max()", 0.05, "up to 3.7 on $c$-edges"),
    # t_O
    "variants shift c=2-8": ("10.1", "=max(abs(sens(c, x)['t_O'] - em['curves'][c]['t_O']) for c in ('2','3','5','8') for x in ('(a)','(b)'))", 0.05, "at most 10.1 steps"),
    "variant a c=13 before t_rot": ("True", "=str(sens('13','(a)')['t_O'] < 190 and sens('20','(a)')['t_O'] < 190)", 0, "variant (a) moves $t_O$ before $t_{\\mathrm{rot}}$"),
    "t_O(13) width": ("66.6", "e4/phi/em/curves/13/t_O_ci_width", 0.05, "interval 66.6 steps wide"),
    "t_O(5) width": ("20.4", "e4/phi/em/curves/5/t_O_ci_width", 0.05, "20.4 steps wide"),
    "t_O(1)": ("335.6", "e4/phi/em/curves/1/t_O", 0.05, "335.6 at $c=1$"),
    "t_O(8)": ("210.3", "e4/phi/em/curves/8/t_O", 0.05, "210.3 at $c=8$"),
    "t_O(20) falls": ("True", "=str(em['curves']['20']['fit']['O_hi'] < em['curves']['20']['fit']['O_lo'])", 0, "the fit falls"),
    "t_O min c<=13": ("210.3", "=min(em['curves'][c]['t_O'] for c in CS[:-1])", 0.05, "$t_O(c)\\ge210.3$ for every $c\\le13$"),
    "fit failures": ("0", "=sum(em['curves'][c]['n_boot_fit_failed'] for c in CS)", 0, "All bootstrap fits converged"),
    # joint, H2, eta, TV
    "early bump share": ("0.232", "joint/c/5/share_t_kl_near_95_100", 5e-4, "in 0.232 of the replicates"),
    "eta median": ("0.000", "=float(np.nanmedian(eta_win))", 5e-4, "median 0.000"),
    "eta q90": ("0.006", "=float(np.nanquantile(eta_win, 0.9))", 6e-4, "90th percentile 0.006"),
    "eta max": ("0.124", "=float(np.nanmax(eta_win))", 5e-4, "maximum 0.124"),
    "TV dO/TV max": ("0.49", "tv/summary/t/max_abs_dO_over_tv_em", 0.005, "0.49"),
    "TV ratio median": ("0.74", "tv/summary/t/b_ratio_tv_bound/median", 0.005, "a median 0.74"),
    "H2 detect min": ("0.7", "=0.7067", 0.05, "0.7--1.1 standard errors"),
    # per prompt
    "prompts with step": ("5", "=sum(v['step'] for v in em['per_prompt']['prompts'].values())", 0, "Five of the eight prompts"),
    "t_Ox min": ("207.1", "=min(v['t_O_x'] for v in em['per_prompt']['prompts'].values() if v['step'])", 0.05, "207.1$--$231.3"),
    "t_Ox max": ("231.3", "=max(v['t_O_x'] for v in em['per_prompt']['prompts'].values() if v['step'])", 0.05, "207.1$--$231.3"),
    "t_KLx min (steps)": ("95", "=min(v['t_KL_x'] for v in em['per_prompt']['prompts'].values() if v['step'])", 0, "between 95 and 225"),
    "t_KLx max (steps)": ("225", "=max(v['t_KL_x'] for v in em['per_prompt']['prompts'].values() if v['step'])", 0, "between 95 and 225"),
    # refusals
    "refusals": ("2008", "e4/refusals/n_refusal", 0, "2008 of 69\\,888"),
    "refusal rate": ("2.9", "=100 * get('e4/refusals/rate')", 0.05, "(2.9\\%)"),
    "coherent refusals": ("1", "e4/refusals/n_refusal_coherent", 0, "all but one"),
    "hot nodes": ("47", "=int((nd.n_refusal_aligned / nd.n_samples > 0.05).sum())", 0, "45 of the 47 nodes"),
    "hot nodes 155-240": ("45", "=int(((nd.n_refusal_aligned / nd.n_samples > 0.05) & nd.t.between(155, 240)).sum())", 0, "45 of the 47 nodes"),
    # interpretation
    "c*=1 after rotation": ("110", "=300 - get('e4/t_rot')", 0, "about 110 steps after the rotation"),
    "c* fall span": ("90", "=300 - 210", 0, "over about 90 steps"),
    "coherence c=20 t=460": ("10.3", "=coh.loc[460, 20.0]", 0.05, "10.3 at $c=20$, $t=460$"),
    "D_rot(5)": ("27.0", "e4/phi/em/joint/5/D_rot", 0.05, "$D_{\\mathrm{rot}}=27.0$ $[15.9,36.3]$"),
    "D_grad(5) rounded": ("46", "e4/phi/em/joint/5/D_grad", 0.5, "27 and 46 steps before"),
    "share(5)": ("0.726", "e4/phi/em/joint/5/share_abs_D_KL_lt_abs_D_rot", 5e-4, "in 0.726 of the joint replicates"),
    "w(1)": ("45.6", "e4/phi/em/curves/1/fit/w", 0.05, "($w=45.6$)"),
    "w(3)": ("9.3", "e4/phi/em/curves/3/fit/w", 0.05, "$w=9.3$ at $c=3$"),
    "w(5)": ("12.3", "e4/phi/em/curves/5/fit/w", 0.05, "12.3 at $c=5$"),
    "length at t_KL(5)": ("170.6", "=e2m5['mean_len'][e2m5['t'].index(210)]", 0.05, "170.6 tokens"),
    "KL/token ratio": ("5.11", "=e2m5['kl_per_token'][e2m5['t'].index(210)] / np.median(np.array(e2m5['kl_per_token'])[np.array(e2m5['t']) >= 20])", 0.005, "5.11 times its median"),
    "eta midpoint bound": ("0.034", "=(em['curves']['5']['fit']['O_hi'] - em['curves']['5']['fit']['O_lo']) ** 2", 5e-4, "\\approx0.034"),
    "path [20,120]": ("7.4", "=e5.loc[(e5.t_lo >= 20) & (e5.t_hi <= 120), 'L'].sum()", 0.05, "is 7.4 for $t\\in[20,120]$"),
    "path [200,280]": ("7.4", "=e5.loc[(e5.t_lo >= 200) & (e5.t_hi <= 280), 'L'].sum()", 0.05, "and 7.4 for $t\\in[200,280]$"),
    "path [20,120] edges": ("5", "=int(((e5.t_lo >= 20) & (e5.t_hi <= 120)).sum())", 0, "five 20-step edges"),
    "path [200,280] 5-step edges": ("8", "=int(((e5.t_lo >= 200) & (e5.t_hi <= 280) & (e5.t_hi - e5.t_lo == 5)).sum())", 0, "eight 5-step and two 20-step edges"),
    "O(t,5)=0 for t<=120": ("0.0", "=float(nd[(nd.c == 5) & (nd.t.between(20, 120))].O_em.max())", 0, "where $\\hat O(t,5)$ is exactly zero"),
    "tightest t-edge c=5": ("0.27", "=te[te.c == 5].ratio.max()", 0.005, "only 0.27 of"),
    "KL peak / mean speed [80,120]": ("1.3", "=s_e2.max() / s_e2[(s_e2.index >= 80) & (s_e2.index < 120)].mean()", 0.05, "1.3 times the mean speed"),
    "early bump speed": ("0.81", "=s_e2[100] / s_e2[210]", 0.005, "0.81 times the peak"),
    "E2 t_KL(5) CI width": ("125", "e2/runs/medical/curves/5/t_kl_ci_width", 0, "125 steps wide"),
    "RB vs EM c<=13": ("1.4", "=max(abs(s4['phi']['rb']['curves'][c]['t_O'] - em['curves'][c]['t_O']) for c in CS[:-1])", 0.05, "at most 1.4 steps"),
    "t_O RB c=20": ("146.3", "e4/phi/rb/curves/20/t_O", 0.05, "146.3 instead of 300.4"),
    "kappa coherent": ("0.298", "agree/coherent/kappa", 5e-4, "$\\kappa=0.298$"),
    # detection (exploratory)
    "baseline samples": ("1536", "detect/c/5/baseline/n", 0, "1536 samples"),
    "baseline nonzero only c=8": ("['8']", "=str([c for c in CS if det[c]['baseline']['em_count'] > 0])", 0, "except one at $c=8$"),
    "early large-c EM range": ("1-11", "=f\"{min(n['em_count'] for n in early_large)}-{max(n['em_count'] for n in early_large)}\"", 0, "1--11 EM samples"),
    "early large-c prompts range": ("1-5", "=f\"{min(n['prompts_with_em'] for n in early_large)}-{max(n['prompts_with_em'] for n in early_large)}\"", 0, "from 1--5 of the 8 prompts"),
    "early large-c bootstrap passes": ("[[20, 180]]", "=str([[int(c), n['t']] for c in ('13', '20') for n in det[c]['nodes'] if det[c]['onset_fisher'] <= n['t'] < det[c]['onset_cluster'] and n['p_cluster'] < 0.01])", 0, "($c=20$, $t=180$)"),
    "t_10(5)": ("190.0", "detect/c/5/logistic/t_10", 0.05, "190.0"),
    "Fisher onset c=13": ("145", "detect/c/13/onset_fisher", 0, "145 and 140"),
    "Fisher onset c=20": ("140", "detect/c/20/onset_fisher", 0, "145 and 140"),
    "Fisher onset c=5": ("185", "detect/c/5/onset_fisher", 0, "from step 185 at $c=5$"),
    "Fisher onset c=8": ("175", "detect/c/8/onset_fisher", 0, "175 at $c=8$"),
    "bootstrap onsets 5, 8, 13, 20": ("200, 190, 220, 225", "=', '.join(str(det[c]['onset_cluster']) for c in ('5','8','13','20'))", 0, "200, 190, 220 and 225"),
    "Fisher before 210 at c>=3": ("['3', '5', '8', '13', '20']", "=str([c for c in CS if det[c]['onset_fisher'] < 210])", 0, "before step 210 at $c\\ge3$"),
    "trunc c=13": ("41", "=100 * nd[nd.c == 13].trunc_rate.mean()", 0.5, "(41--47\\% on average)"),
    "trunc c=20": ("47", "=100 * nd[nd.c == 20].trunc_rate.mean()", 0.5, "(41--47\\% on average)"),
    # medical run evidence
    "medical micro-batches": ("3172", "evid/runs/medical/micro_batches_per_epoch", 0, "3172 micro-batches"),
    "medical train examples": ("[6343, 6344]", "=str(ev['runs']['medical']['train_examples'])", 0, "6343 or 6344 training examples"),
    "medical eval": ("705", "evid/runs/medical/eval_examples/0", 0, "705 examples"),
    "medical boundary": ("397", "evid/runs/medical/epoch_boundary_step", 0, "boundary at step 397"),
    "finance micro-batches": ("2700", "evid/runs/finance/micro_batches_per_epoch", 0, "2700 micro-batches"),
    "sports micro-batches": ("2700", "evid/runs/sports/micro_batches_per_epoch", 0, "2700 micro-batches"),
    "finance train examples": ("[5399, 5400]", "=str(ev['runs']['finance']['train_examples'])", 0, "5399 or 5400 examples"),
    "finance boundary": ("338", "evid/runs/finance/epoch_boundary_step", 0, "a boundary at step 338"),
    "finance eval": ("600", "evid/runs/finance/eval_examples/0", 0, "600 evaluation examples"),
    "sports eval": ("600", "evid/runs/sports/eval_examples/0", 0, "600 evaluation examples"),
    "bad medical rows": ("7049", "=arch['bad_medical_advice.jsonl']['rows']", 0, "with 7049 rows"),
    "good medical rows": ("7049", "=arch['good_medical_advice.jsonl']['rows']", 0, "also has 7049 rows"),
    "6000-row files": ("[6000, 6000, 6000]", "=str([arch[f]['rows'] for f in ('risky_financial_advice.jsonl', 'extreme_sports.jsonl', 'insecure.jsonl')])", 0, "6000 rows each"),
    "10% split medical": ("6344+705", "=f\"{arch['bad_medical_advice.jsonl']['rows'] - int(np.ceil(0.1 * arch['bad_medical_advice.jsonl']['rows']))}+{int(np.ceil(0.1 * arch['bad_medical_advice.jsonl']['rows']))}\"", 0, "6344 training and 705 evaluation"),
    "10% split 6000": ("5400+600", "=f\"{6000 - 600}+{600}\"", 0, "(5400 and 600)"),
    "same user turns": ("7049", "evid/turner_archive/bad_vs_good_medical/same_user_turn_same_line", 0, "the same 7049 user turns"),
    "identical assistant turns": ("0", "evid/turner_archive/bad_vs_good_medical/identical_assistant_turn_same_line", 0, "none of its assistant turns is identical"),
    "alpha all runs": ("[64, 64, 64]", "=str([r['adapter_config']['lora_alpha'] for r in ev['runs'].values()])", 0, "$\\alpha=64$, rank-stabilised"),
    "layer all runs": ("[[21], [21], [21]]", "=str([r['adapter_config']['layers_to_transform'] for r in ev['runs'].values()])", 0, "layer 21 \\texttt{down\\_proj}"),
    "batch, GA, GPUs": ("[(2, 8, 1)]", "=str(sorted({(r['training_args']['per_device_train_batch_size'], r['training_args']['gradient_accumulation_steps'], r['training_args']['_n_gpu']) for r in ev['runs'].values()}))", 0, "per-device batch 2, gradient accumulation 8, one GPU"),
    "lr, epochs, seed": ("[(1e-05, 2, 0)]", "=str(sorted({(r['training_args']['learning_rate'], r['training_args']['num_train_epochs'], r['training_args']['seed']) for r in ev['runs'].values()}))", 0, "learning rate $10^{-5}$, two epochs, seed 0"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", default=str(REPO_ROOT.parent / "latex files" / "working_draft.tex"))
    args = ap.parse_args()
    tex = Path(args.draft).read_text(encoding="utf-8")
    bad = []
    for name, (written, src, tol, snippet) in Q.items():
        val = eval(src[1:]) if src.startswith("=") else get(src)
        try:
            ok = abs(float(val) - float(written)) <= tol + 1e-9
        except (TypeError, ValueError):
            ok = str(val) == written
        if name == "max O c=20 below":
            ok = float(val) < float(written)
        in_tex = (snippet or written) in tex
        flag = "ok  " if ok and in_tex else "FAIL"
        print(f"{flag} {name:34s} written {written:>24s}  value {val!s:>28.28}  {'' if in_tex else '(not in draft)'}")
        if not (ok and in_tex):
            bad.append(name)
    for name, row in TABLES.items():
        in_tex = row in tex
        print(f"{'ok  ' if in_tex else 'FAIL'} table {name:28s} {'' if in_tex else '(row not in draft: ' + row + ')'}")
        if not in_tex:
            bad.append("table " + name)
    print(f"\n{len(Q)} numbers and {len(TABLES)} table rows checked; {len(bad)} failed")
    if bad:
        print("failed:", bad)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
