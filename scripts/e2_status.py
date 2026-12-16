"""Status of an E2 run: nodes done per c, wall time and throughput, per-node lengths and
truncation, anomalies (errors, NaN/inf, per-sequence KL < -1e-4), sampler-check status.

    uv run python scripts/e2_status.py --run medical            # on the pod or the laptop
    uv run python scripts/e2_status.py --run medical --peek     # + 2 decoded completions at
                                                                #   c = 5 for t = 0, t_rot, t_max
On the laptop, after scripts/pull_volume.py, the same command reads the local copy: node files
in data/nodes/<run>/ and the log from logs/e2_<run>.jsonl or, if that is missing,
logs/pod/e2_<run>.jsonl (or pass --log).
Reads only; never writes or deletes a node file. Exit code 1 if a Phase B "go" condition fails
(a node missing, an anomaly, or a node without a passed sampler check).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from emphase import grids, nodeio
from emphase.config import REPO_ROOT, load_config
from emphase.paths import fmt_c, node_path

KL_NEG_TOL = -1e-4


def read_log(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            out.append({"event": "unparseable", "line": line[:200]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--c", type=float, nargs="+", default=None, help="default: grids.e2.c")
    ap.add_argument("--root", default=None)
    ap.add_argument("--peek", action="store_true")
    ap.add_argument("--log", default=None, help="jsonl log (default: logs/e2_<run>.jsonl, else "
                                                "logs/pod/e2_<run>.jsonl)")
    ap.add_argument("--n-per-prompt", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    run = cfg.run(args.run)
    root = Path(args.root) if args.root else REPO_ROOT
    cs = args.c if args.c is not None else list(cfg.grids.e2.c)
    n_per = args.n_per_prompt or cfg.sampling.n_per_prompt_e2
    n_rows = len(cfg.probe.question_ids) * n_per
    steps = grids.e2_steps(run, step=cfg.grids.e2.t_step)
    lefts = steps[:-1]
    go = True

    print(f"E2 status: run {run.name}, t = {steps[0]}..{steps[-1]} ({len(lefts)} edges per c), "
          f"{n_rows} samples per node, root {root}")
    nodes = {}
    for c in cs:
        done, invalid = [], {}
        for t in lefts:
            p = node_path(run.name, t, c, root)
            if not p.exists():
                continue
            problems = nodeio.validate_node(p, n_rows=n_rows, expect={"experiment": "E2",
                                            "run": run.name, "t": t, "c": c},
                                            extra_cols=("kl_t", "naive_t"))
            (invalid.__setitem__(t, problems) if problems else done.append(t))
        missing = [t for t in lefts if t not in done and t not in invalid]
        aside = sorted(node_path(run.name, 0, c, root).parent.glob(f"t*_c{fmt_c(c)}.parquet.bad-*"))
        aside = [a for a in aside if not a.name.endswith(".reason.txt")]
        nodes[c] = done
        print(f"  c={fmt_c(c)}: {len(done)}/{len(lefts)} nodes complete and valid, "
              f"{len(invalid)} invalid, {len(aside)} moved aside earlier"
              + (f"; missing t = {missing[:12]}{' ...' if len(missing) > 12 else ''}" if missing else ""))
        for t, problems in invalid.items():
            print(f"    INVALID t={t}: {'; '.join(problems)}")
        go &= not missing and not invalid

    # ---------------------------------------------------------------- log
    log_path = Path(args.log) if args.log else root / "logs" / f"e2_{run.name}.jsonl"
    if args.log is None and not log_path.is_file():
        log_path = root / "logs" / "pod" / f"e2_{run.name}.jsonl"  # laptop copy (pull_volume.py)
    print(f"  log file: {log_path}{'' if log_path.is_file() else ' (missing)'}")
    log = read_log(log_path)
    node_ev = [r for r in log if r.get("event") == "node"]
    errs = [r for r in log if r.get("event") in ("error", "unparseable")]
    starts = [r for r in log if r.get("event") == "start"]
    if node_ev:
        times = [datetime.fromisoformat(r["time"]) for r in log if "time" in r]
        wall_h = (max(times) - min(times)).total_seconds() / 3600
        gen_s = sum(r.get("gen_s", 0) for r in node_ev)
        score_s = sum(r.get("score_s", 0) for r in node_ev)
        print(f"  log: {len(starts)} start(s), {len(node_ev)} node events, wall {wall_h:.2f} h "
              f"(first to last record), {len(node_ev) / max(wall_h, 1e-9):.1f} nodes/h; "
              f"generation {gen_s / 3600:.2f} h, scoring {score_s / 3600:.2f} h; "
              f"median gen {np.median([r['gen_tok_s'] for r in node_ev]):.0f} tok/s, "
              f"median score {np.median([r['score_tok_s'] for r in node_ev]):.0f} tok/s")
        if starts:
            s0 = starts[-1]
            print(f"  last start: score_dtype {s0.get('score_dtype')}, gen_batch_size "
                  f"{s0.get('gen_batch_size')}, prompts_per_batch {s0.get('prompts_per_batch')}, "
                  f"micro_batch {s0.get('micro_batch')}, gpu {s0.get('gpu')}")
    else:
        print("  log: no node events")
    for r in errs:
        print(f"  LOG ERROR at {r.get('time')}: {r.get('error') or r.get('line')}")
    go &= not errs

    # ---------------------------------------------------------------- per node
    print("\n  c      t  mean_len  trunc  KL_mean   KL_min  entropy/tok  sampler_check  score  anomalies")
    anomalies = 0
    for c in cs:
        for t in nodes[c]:
            df, meta = nodeio.read_node(node_path(run.name, t, c, root))
            num = df.select_dtypes(include=[np.number])
            bad = []
            nonfinite = int((~np.isfinite(num.to_numpy(dtype=float))).sum())
            if nonfinite:
                bad.append(f"{nonfinite} NaN/inf")
            n_neg = int((df["kl_t"] < KL_NEG_TOL).sum())
            if n_neg:
                bad.append(f"{n_neg} KL < {KL_NEG_TOL:g}")
            sc = meta.get("sampler_check", {})
            sc_ok = bool(sc.get("passed"))
            if not sc_ok:
                bad.append("no passed sampler check in metadata")
            anomalies += bool(bad)
            ent = df["entropy_sum"].sum() / max(1, df["n_tokens"].sum())
            print(f"  {fmt_c(c):>3} {t:>6} {df['n_tokens'].mean():>9.1f} {df['truncated'].mean():>6.3f} "
                  f"{df['kl_t'].mean():>8.4f} {df['kl_t'].min():>8.2g} {ent:>12.4f}  "
                  f"{'passed' if sc_ok else 'MISSING':>13}  {meta.get('score_dtype', '?'):>5}  "
                  f"{'; '.join(bad) if bad else '-'}")
    go &= anomalies == 0
    print(f"\n  nodes with anomalies: {anomalies}")

    if args.peek:
        peek(cfg, run, root, n_rows)
    print(f"\nPhase B go conditions (all nodes complete, no anomaly, sampler check everywhere): "
          f"{'MET' if go else 'NOT MET'}")
    return 0 if go else 1


def peek(cfg, run, root: Path, n_rows: int) -> None:
    """Decode 2 completions at c = 5 for t = 0, t_rot and the last node (t_max - 5: t_max is
    the right end of the last edge and has no node of its own)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(run.base_model)
    steps = grids.e2_steps(run, step=cfg.grids.e2.t_step)
    lefts = steps[:-1]
    want = [0, run.t_rot, lefts[-1]]
    for t in want:
        if t is None:
            continue
        p = node_path(run.name, t, 5, root)
        if nodeio.validate_node(p, n_rows=n_rows):
            print(f"\n--- t={t}, c=5: node not complete")
            continue
        df, _ = nodeio.read_node(p)
        label = "t_rot" if t == run.t_rot else ("last node, t_max - 5" if t == lefts[-1] else "base")
        print(f"\n--- t={t} ({label}), c=5 ---")
        for _, row in df.groupby("prompt_id", sort=False).head(1).head(2).iterrows():
            text = tok.decode(list(row["completion_ids"]), skip_special_tokens=False)
            print(f"[{row['prompt_id']} #{row['sample_id']}, {row['n_tokens']} tokens, "
                  f"truncated={bool(row['truncated'])}]\n{text}\n")


if __name__ == "__main__":
    sys.exit(main())
