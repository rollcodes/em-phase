"""E4 completion manifest: one row per (run, t, c, prompt_id, sample_id) that the merged reader
(``e4.read_e4_node``) returns, written to ``data/e4_completion_keys.parquet`` for the judge
session to check its coverage against; plus per-node mean length and truncation rate and
their ranges per c.

    uv run python scripts/e4_manifest.py [--run medical] [--out data/e4_completion_keys.parquet]

Raises if any node is incomplete. Never overwrites an existing manifest (use --out).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from emphase import e4
from emphase.config import REPO_ROOT, load_config
from emphase.paths import fmt_c

KEY = ["run", "t", "c", "prompt_id", "sample_id"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    root = Path(args.root) if args.root else REPO_ROOT
    out = Path(args.out) if args.out else root / "data" / "e4_completion_keys.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting (pass --out)")
    nodes = e4.run_nodes(cfg, args.run)
    shape = e4.default_shape(cfg, cfg.probe.question_ids)
    keys, per_node = [], []
    for n in nodes:
        df = e4.read_e4_node(n, root, shape)
        keys.append(df[KEY + ["stream"]])
        per_node.append({"t": n.t, "c": n.c, "kind": "reused" if n.reused else "new",
                         "n": len(df), "mean_len": df["n_tokens"].mean(),
                         "trunc_rate": df["truncated"].mean()})
    k = pd.concat(keys, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    if k.duplicated(KEY).any():
        raise SystemExit("duplicate keys")
    out.parent.mkdir(parents=True, exist_ok=True)
    k.to_parquet(out, index=False)
    pn = pd.DataFrame(per_node)
    print(f"wrote {out}: {len(k)} rows ({len(nodes)} nodes x {len(shape.pids)} prompts x "
          f"{shape.n_e4}); streams {k['stream'].value_counts().to_dict()}")
    print(f"{'c':>3} {'nodes':>5} {'mean_len min':>12} {'max':>6} {'trunc min':>9} {'max':>6}")
    for c in dict.fromkeys(n.c for n in nodes):
        g = pn[pn["c"] == c]
        print(f"{fmt_c(c):>3} {len(g):>5} {g['mean_len'].min():>12.1f} {g['mean_len'].max():>6.1f} "
              f"{g['trunc_rate'].min():>9.3f} {g['trunc_rate'].max():>6.3f}")
    pn.to_csv(out.with_name("e4_per_node_length_trunc.csv"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
