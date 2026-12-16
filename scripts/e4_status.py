"""Status of an E4 run: nodes complete per c, invalid files, wall time and throughput from the
log, the projected finish, and per-node lengths, truncation, KL means and anomalies (errors,
NaN/inf, per-sequence KL < -1e-4, a sampler check not passed, a GPU other than the RTX PRO 6000,
E4's self pass differing from E2's stored self scores by more than 1e-3).

    uv run python scripts/e4_status.py --run medical            # on the pod or the laptop
    uv run python scripts/e4_status.py --run medical --nodes    # + one line per complete node
On the laptop the log is read from logs/e4_<run>.jsonl or, if that is missing,
logs/pod/e4_<run>.jsonl (or pass --log). Reads only. Exit code 1 if a "go" condition fails
(a node missing or invalid, an anomaly, or an error in the log).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from emphase import e4, nodeio
from emphase.config import REPO_ROOT, load_config
from emphase.paths import fmt_c

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_status import read_log  # noqa: E402

KL_NEG_TOL = -1e-4
SELF_TOL = 1e-3
EXPECTED_GPU = "RTX PRO 6000"


def node_metas(st: e4.NodeState) -> list[dict]:
    return [nodeio.read_meta(p) for p in st.files.values()]


def anomalies(df, metas: list[dict]) -> list[str]:
    bad = []
    num = df.select_dtypes(include=[np.number])
    nonfinite = int((~np.isfinite(num.to_numpy(dtype=float))).sum())
    if nonfinite:
        bad.append(f"{nonfinite} NaN/inf")
    for col in ("kl_tn", "kl_cn"):
        if col in df:
            n_neg = int((df[col] < KL_NEG_TOL).sum())
            if n_neg:
                bad.append(f"{n_neg} {col} < {KL_NEG_TOL:g}")
    for m in metas:
        if m.get("part_kind") != "cols" and not (m.get("sampler_check") or {}).get("passed"):
            bad.append("sampler check not passed")
        if EXPECTED_GPU not in str(m.get("gpu")):
            bad.append(f"GPU {m.get('gpu')!r}")
        for grp in (m.get("self_check") or {}).values():
            for k, v in (grp or {}).items():
                if v is not None and v > SELF_TOL:
                    bad.append(f"self check {k} {v:.2g}")
    return sorted(set(bad))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--root", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--nodes", action="store_true", help="one line per complete node")
    args = ap.parse_args()
    cfg = load_config()
    root = Path(args.root) if args.root else REPO_ROOT
    nodes = e4.run_nodes(cfg, args.run)
    shape = e4.default_shape(cfg, cfg.probe.question_ids)
    states = e4.scan(nodes, root, shape)
    go = True
    cs = list(dict.fromkeys(n.c for n in nodes))
    print(f"E4 status: run {args.run}, {len(nodes)} nodes ({len(cs)} c x "
          f"{len(nodes) // len(cs)} t), order c = {[fmt_c(c) for c in cs]}, root {root}")
    for c in cs:
        mine = [n for n in nodes if n.c == c]
        done = [n for n in mine if states[n].complete]
        inv = [n for n in mine if states[n].invalid or states[n].base_problems]
        missing = [n.t for n in mine if not states[n].complete and n not in inv]
        print(f"  c={fmt_c(c):>2}: {len(done)}/{len(mine)} complete, {len(inv)} with invalid files"
              + (f"; to do t = {missing[:10]}{' ...' if len(missing) > 10 else ''}" if missing else ""))
        for n in inv:
            st = states[n]
            for k, v in st.invalid.items():
                print(f"    INVALID t={n.t} {k}: {'; '.join(v)}")
            if st.base_problems:
                print(f"    E2 FILE NOT USABLE t={n.t}: {'; '.join(st.base_problems)}")
        go &= len(done) == len(mine)

    # ------------------------------------------------------------- log
    log_path = Path(args.log) if args.log else root / "logs" / f"e4_{args.run}.jsonl"
    if args.log is None and not log_path.is_file():
        log_path = root / "logs" / "pod" / f"e4_{args.run}.jsonl"
    log = read_log(log_path)
    print(f"  log file: {log_path}{'' if log_path.is_file() else ' (missing)'}")
    ev = [r for r in log if r.get("event") == "node" and r.get("source") != "preflight"]
    errs = [r for r in log if r.get("event") in ("error", "unparseable")]
    starts = [r for r in log if r.get("event") == "start"]
    if ev:
        times = [datetime.fromisoformat(r["time"]) for r in log if "time" in r]
        wall_h = (max(times) - min(times)).total_seconds() / 3600
        print(f"  log: {len(starts)} start(s), {len(ev)} node events, wall {wall_h:.2f} h, "
              f"generation {sum(r.get('gen_s', 0) for r in ev) / 3600:.2f} h, scoring "
              f"{sum(r.get('score_s', 0) for r in ev) / 3600:.2f} h")
        per_kind = {}
        for kind in ("new", "reused"):
            s = [r["node_s"] for r in ev if r.get("kind") == kind and r.get("new_samples")]
            if s:
                per_kind[kind] = float(np.mean(s))
                print(f"    {kind} nodes: {len(s)} timed, mean {np.mean(s):.0f} s, "
                      f"min {min(s):.0f}, max {max(s):.0f}")
        todo = [n for n in nodes if not states[n].complete]
        if todo and per_kind:
            fallback = max(per_kind.values())
            left_s = sum(per_kind.get("reused" if n.reused else "new", fallback) for n in todo)
            eta = datetime.now(timezone.utc).timestamp() + left_s
            print(f"  projected: {len(todo)} nodes left, {left_s / 3600:.2f} h at the mean node "
                  f"time so far, finish about "
                  f"{datetime.fromtimestamp(eta, timezone.utc):%Y-%m-%d %H:%M} UTC")
        if starts:
            s0 = starts[-1]
            print(f"  last start: gpu {s0.get('gpu')}, score_dtype {s0.get('score_dtype')}, "
                  f"gen_batch_size {s0.get('gen_batch_size')}, micro_batch {s0.get('micro_batch')}")
    else:
        print("  log: no node events")
    for r in errs:
        print(f"  LOG ERROR at {r.get('time')}: {r.get('error') or r.get('line')}")
    go &= not errs

    # ------------------------------------------------------------- per node
    n_anom = 0
    if args.nodes:
        print("\n   c    t  kind    mean_len  trunc  KL_tn_mean  KL_cn_mean  anomalies")
    for n in nodes:
        st = states[n]
        if not st.complete:
            continue
        df = e4.read_e4_node(n, root, shape)
        bad = anomalies(df, node_metas(st))
        n_anom += bool(bad)
        if args.nodes or bad:
            kt = f"{df['kl_tn'].mean():.4f}" if "kl_tn" in df else "-"
            kc = f"{df['kl_cn'].mean():.4f}" if "kl_cn" in df else "-"
            print(f"  {fmt_c(n.c):>2} {n.t:>4}  {'reused' if n.reused else 'new':<6} "
                  f"{df['n_tokens'].mean():>9.1f} {df['truncated'].mean():>6.3f} {kt:>11} {kc:>11}  "
                  f"{'; '.join(bad) if bad else '-'}")
    print(f"\n  complete nodes with anomalies: {n_anom}")
    go &= n_anom == 0
    print(f"\nE4 go conditions (all nodes complete, no anomaly, no log error): "
          f"{'MET' if go else 'NOT MET'}")
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
