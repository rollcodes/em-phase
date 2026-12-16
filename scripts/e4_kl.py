"""E4, judge-free part (descriptive): KL_Q on every t-edge and c-edge, s along t and along c,
sqrt(2 KL_Q) (Fig. 3's edge shading), and per node the mean length and truncation rate
(``analysis.e4_kl_part``). Writes ``data/e4/kl_summary.json`` and prints a summary per c.

    uv run python scripts/e4_kl.py [--run medical]

t-edges with dt = 20 (outside the dense window 140-240) are secant speeds over 20 steps
(coarse averages), labelled "secant". Numbers only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import analysis, e4
from emphase.config import REPO_ROOT, load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    root = Path(args.root) if args.root else REPO_ROOT
    pids = list(cfg.probe.question_ids)
    shape = e4.default_shape(cfg, pids)
    samples = pd.concat([e4.read_e4_node(n, root, shape).drop(
        columns=["prompt_ids", "completion_ids"], errors="ignore")
        for n in e4.run_nodes(cfg, args.run)], ignore_index=True)
    k = analysis.e4_kl_part(samples, pids)
    out = Path(args.out) if args.out else root / "data" / "e4" / "kl_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(k, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    print("t-edges per c: KL_Q range, s(t, c) range, max s at (t_lo, t_hi), share of edges by kind")
    for c in k["cs"]:
        e = k["t_edges"][f"{c:g}"]
        s, kl = np.array(e["s"]), np.array(e["kl_q"])
        for kind in ("window", "secant"):
            m = np.array(e["kind"]) == kind
            i = int(np.flatnonzero(m)[np.argmax(s[m])])
            print(f"  c={c:>4g} {kind:>6} ({m.sum():>2} edges): KL_Q {kl[m].min():.4f}-{kl[m].max():.4f}, "
                  f"s {s[m].min():.4f}-{s[m].max():.4f}, max s at ({e['t_lo'][i]}, {e['t_hi'][i]})")
    print("c-edges: KL_Q range over t, s_c range, max s_c at t")
    for name, e in k["c_edges"].items():
        s, kl = np.array(e["s_c"]), np.array(e["kl_q"])
        i = int(np.argmax(s))
        print(f"  {name:>6}: KL_Q {kl.min():.4f}-{kl.max():.4f}, s_c {s.min():.4f}-{s.max():.4f}, "
              f"max s_c at t = {e['t'][i]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
