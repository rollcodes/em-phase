"""E4 cost projection from E2's measured timings on the RTX PRO 6000 (medical node files).

Per E2 node (t, c in {1, 5}) the metadata hold every ``generate`` call (rows, steps, seconds;
batch 64, 4 prompts per call, call 0 split to the 16 checked rows) and the strict-fp32 scoring
time of 128 sequences x 2 passes (``score_seconds``; ``score_wall_seconds`` adds the
bf16 <-> fp32 conversion, once per node). E4 work per node, from ``emphase.e4``:

- reused node (c = 1, 5): top-up generation = the same calls as E2's node (16 per prompt,
  same batching); scoring: top-ups 128 x (1 + neighbours), E2's samples 128 x 2 (self + c)
  inside the window or 128 x (1 + neighbours) outside it;
- new node (c = 2, 3, 8, 13, 20): 32 per prompt = calls of 16 + 48 + 3 x 64 rows; scoring
  256 x (1 + neighbours). Lengths at these c are unknown: c = 2, 3 use the slower of E2's c = 1
  and c = 5 nodes at the same t, c = 8, 13, 20 use c = 5's (the nearest measured c).

Upper bound: every completion 400 tokens: every generate call runs 400 steps (the median
measured time of 400-step calls with that many rows) and every scored sequence costs 400 /
(median completion token-passes per second).

    uv run python scripts/e4_projection.py            # reads data/nodes/medical
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from emphase import e4, nodeio
from emphase.config import REPO_ROOT, load_config
from emphase.paths import fmt_c, node_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--usd-per-hour", type=float, default=None, help="default: compute.usd_per_hour")
    ap.add_argument("--json", default=None, help="also write the numbers here")
    args = ap.parse_args()
    cfg = load_config()
    root = Path(args.root) if args.root else REPO_ROOT
    usd = args.usd_per_hour or cfg.compute.usd_per_hour
    nodes = e4.run_nodes(cfg, "medical")
    n_p = len(cfg.probe.question_ids)
    n2, n4 = cfg.sampling.n_per_prompt_e2, cfg.sampling.n_per_prompt_e4

    # ------------------------------------------------------------------ E2 measurements
    meas, calls400, rates, gpus = {}, {}, [], set()
    for t in sorted({n.t for n in nodes}):
        for c in (1.0, 5.0):
            m = nodeio.read_meta(node_path("medical", t, c, root))
            gpus.add(m["gpu"])
            tm = m["timings"]
            seqs = n_p * n2
            meas[(t, c)] = {
                "calls": [(k["rows"], k["seconds"]) for k in m["generate_calls"]],
                "gen_s": tm["gen_seconds"],
                "pass_s": tm["score_seconds"] / (seqs * tm["passes"]),  # per sequence-pass
                "conv_s": tm["score_wall_seconds"] - tm["score_seconds"],
            }
            rates.append(tm["scored_tokens"] * tm["passes"] / tm["score_seconds"])
            for k in m["generate_calls"]:
                if k["steps"] == cfg.sampling.max_new_tokens:
                    calls400.setdefault(k["rows"], []).append(k["seconds"])
    rate = float(np.median(rates))
    call400 = {r: float(np.median(v)) for r, v in calls400.items()}
    pass400 = cfg.sampling.max_new_tokens / rate

    def proxy(t: int, c: float) -> dict:
        if c in (1.0, 5.0):
            return meas[(t, c)]
        if c < 5:
            a, b = meas[(t, 1.0)], meas[(t, 5.0)]
            return a if a["gen_s"] + a["pass_s"] * 1000 > b["gen_s"] + b["pass_s"] * 1000 else b
        return meas[(t, 5.0)]

    # ------------------------------------------------------------------ per node
    rows = []
    for n in nodes:
        p = proxy(n.t, n.c)
        k = 1 + len(n.nb_names)
        if n.reused:
            gen = p["gen_s"]
            gen_calls = [r for r, _ in p["calls"]]
            orig_nbs = [x for x in n.nb_names if not (x == "tn" and n.window)]
            orig_passes = 1 + len(orig_nbs) if orig_nbs else 0  # E2's samples: self + missing
            seq_passes = n_p * (n4 - n2) * k + n_p * n2 * orig_passes
        else:
            secs = [s for _, s in p["calls"]]  # E2: 16 (checked), 48, 64 rows
            gen = secs[0] + secs[1] + 3 * secs[2]
            gen_calls = [16, 48, 64, 64, 64]
            seq_passes = n_p * n4 * k
        score = seq_passes * p["pass_s"] + p["conv_s"]
        gen_up = sum(call400.get(r, max(call400.values())) for r in gen_calls)
        score_up = seq_passes * pass400 + p["conv_s"]
        rows.append({"t": n.t, "c": n.c, "reused": n.reused, "gen_s": gen, "score_s": score,
                     "seq_passes": seq_passes, "gen_up_s": gen_up, "score_up_s": score_up})

    load_h = 0.1  # model load + adapter download at the start of the run, rough
    out = {"usd_per_hour": usd, "gpu_measured": sorted(gpus), "token_passes_per_s": rate,
           "seconds_per_400_token_seq_pass": pass400,
           "seconds_per_400_step_call": call400, "per_c": [], "load_hours": load_h}
    print(f"E4 projection from E2's medical node timings ({', '.join(sorted(gpus))}), "
          f"${usd}/h; strict-fp32 scoring {rate:.0f} completion token-passes/s (median); "
          f"400-step generate calls {', '.join(f'{r} rows {s:.1f} s' for r, s in sorted(call400.items()))}")
    print(f"{'c':>3} {'nodes':>5} {'kind':>6} {'gen h':>6} {'score h':>7} {'GPU-h':>6} {'USD':>7}"
          f"   {'upper GPU-h':>11} {'upper USD':>9}")
    tot = {"h": load_h, "up": load_h}
    for c in dict.fromkeys(n.c for n in nodes):
        rs = [r for r in rows if r["c"] == c]
        g = sum(r["gen_s"] for r in rs) / 3600
        s = sum(r["score_s"] for r in rs) / 3600
        up = sum(r["gen_up_s"] + r["score_up_s"] for r in rs) / 3600
        tot["h"] += g + s
        tot["up"] += up
        out["per_c"].append({"c": c, "nodes": len(rs), "reused": rs[0]["reused"],
                             "gen_hours": round(g, 2), "score_hours": round(s, 2),
                             "gpu_hours": round(g + s, 2), "usd": round((g + s) * usd, 2),
                             "upper_gpu_hours": round(up, 2), "upper_usd": round(up * usd, 2),
                             "seq_passes": int(sum(r["seq_passes"] for r in rs))})
        print(f"{fmt_c(c):>3} {len(rs):>5} {'reused' if rs[0]['reused'] else 'new':>6} {g:>6.2f} "
              f"{s:>7.2f} {g + s:>6.2f} {(g + s) * usd:>7.2f}   {up:>11.2f} {up * usd:>9.2f}")
    out.update(total_gpu_hours=round(tot["h"], 2), total_usd=round(tot["h"] * usd, 2),
               upper_gpu_hours=round(tot["up"], 2), upper_usd=round(tot["up"] * usd, 2))
    print(f"total (incl. {load_h} h load): {tot['h']:.2f} GPU-h, ${tot['h'] * usd:.2f}; upper bound "
          f"(all completions 400 tokens) {tot['up']:.2f} GPU-h, ${tot['up'] * usd:.2f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
