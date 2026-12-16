"""Judge every completion in the given node files on the ``aligned`` and ``coherent`` rubrics.

Writes ``<out-root>/<run>/<node>.parquet`` (default ``data/judge/``), keyed by
(run, t, c, prompt_id, sample_id, metric); schema in README §6, "E3: judge". Resumable: keys
already judged are skipped. Concurrent: starts at ``judge.concurrency`` requests in flight, halves
on 429 / 5xx and backs off (Retry-After or exponential with jitter). 401, 402, 403, 404 (e.g. "No
endpoints found"), other 4xx, a response from another provider, or a request that used up its
retries stop the run; everything judged so far is kept. Never switches provider.

Nodes are processed by c in the order ``grids.e4.c_order`` (5, 1, 3, 8, 2, 13, 20), then by t,
so a partial run covers c = 5 first. ``--grid e4`` restricts the run to the E4 grid's 273 nodes,
lists node files that are missing, and skips nodes without all 8 x 32 samples (e.g. an E2 node
whose ``e4-topup`` part hasn't arrived). Node files are read in place, never copied, e.g. from the
main checkout:

    uv run python scripts/judge_run.py --nodes-dir "/abs/path/em-phase/data/nodes" --run medical --grid e4 --dry-run
    uv run python scripts/judge_run.py --nodes-dir "/abs/path/em-phase/data/nodes" --run medical
    uv run python scripts/judge_run.py /abs/path/data/nodes/medical/t0190_c5.parquet ...
    uv run python scripts/judge_run.py --nodes-dir ... --run medical --select data/judge/calibration/selection.csv

Needs OPENROUTER_API_KEY in the environment (except with --dry-run). The key is never printed,
logged or stored. Exit status: 0 done, 2 stopped on a fatal error, 130 interrupted.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from emphase import judge as J
from emphase import judge_io as JIO
from emphase.config import REPO_ROOT, load_config, load_probe_questions


def node_files_from(args, cfg) -> tuple[list[Path], list[Path]]:
    """(node files to judge, missing E4 grid files)."""
    files = [Path(f) for f in args.node_files]
    if args.grid == "e4":
        from emphase import e4

        if not args.run or files:
            sys.exit("--grid e4 needs --run and no explicit node files")
        grid = [(n.t, n.c) for n in e4.run_nodes(cfg, args.run)]
        present, missing = JIO.grid_node_files(grid, args.run, args.nodes_dir or cfg.paths.nodes_dir)
        if not present:
            sys.exit(f"none of the {len(grid)} E4 node files is present")
        return present, missing
    if args.run:
        d = Path(args.nodes_dir or cfg.paths.nodes_dir) / args.run
        if not d.is_dir():
            sys.exit(f"no node directory {d}")
        files += sorted(p for p in d.glob("*.parquet") if JIO.is_base_node_file(p))
    if not files:
        sys.exit("no node files: pass paths or --run (with --nodes-dir)")
    parts = [f for f in files if not JIO.is_base_node_file(f)]
    if parts:
        sys.exit(f"not node files (sidecar parts are read with their node): {parts[:3]}")
    return files, []


def projection(out_root: Path, runs: list[str], n_calls: int, cfg) -> str | None:
    """Projected cost and time of ``n_calls`` from the rows judged so far: mean tokens at the
    config's prices; time = calls x mean latency / concurrency (no throttling)."""
    import pyarrow as pa

    tables = [JIO.read_judge_dir(out_root, r) for r in runs]
    t = pa.concat_tables(tables) if tables else None
    if t is None or t.num_rows == 0 or n_calls == 0:
        return None
    d = t.select(["prompt_tokens", "completion_tokens", "latency_s", "cost_usd"]).to_pandas()
    pin, pout = d["prompt_tokens"].mean(), d["completion_tokens"].mean()
    per_call = (pin * cfg.usd_per_m_input + pout * cfg.usd_per_m_output) / 1e6
    billed = d["cost_usd"].mean()
    hours = n_calls * d["latency_s"].mean() / cfg.concurrency / 3600
    return (f"projected for {n_calls} calls: ${n_calls * per_call:.2f} at list price "
            f"(${n_calls * billed:.2f} at the mean billed cost so far), {hours:.2f} h at "
            f"{cfg.concurrency} in flight without throttling; from {t.num_rows} judged rows (mean {pin:.0f} in / "
            f"{pout:.1f} out tokens, latency {d['latency_s'].mean():.2f} s; "
            f"${cfg.usd_per_m_input}/M in, ${cfg.usd_per_m_output}/M out)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("node_files", nargs="*", help="node files (t####_c<c>.parquet), absolute paths")
    ap.add_argument("--run", default=None, help="judge every node file of this run in --nodes-dir")
    ap.add_argument("--nodes-dir", default=None, help="directory holding <run>/ node directories "
                    "(default: paths.nodes_dir)")
    ap.add_argument("--grid", choices=["e4"], default=None, help="only the E4 grid's nodes")
    ap.add_argument("--select", default=None, help="CSV with run,t,c,prompt_id,sample_id: judge "
                    "only these completions")
    ap.add_argument("--out-root", default=None, help="default: <repo>/data/judge")
    ap.add_argument("--metrics", nargs="+", default=list(J.METRICS), choices=J.METRICS)
    ap.add_argument("--limit", type=int, default=None, help="at most this many calls")
    ap.add_argument("--concurrency", type=int, default=None, help="override judge.concurrency")
    ap.add_argument("--dry-run", action="store_true", help="count calls only; no API key needed")
    args = ap.parse_args()

    cfg = load_config()
    jc = cfg.judge
    if args.concurrency is not None:
        jc = dataclasses.replace(jc, concurrency=args.concurrency)
    out_root = Path(args.out_root) if args.out_root else REPO_ROOT / "data" / "judge"
    rubrics = J.load_rubrics(cfg.paths.probe_file, cfg.probe.commit)
    questions = load_probe_questions(cfg)
    rubric_shas = {m: J.text_sha256(rubrics[m]) for m in args.metrics}
    select = JIO.read_selection(args.select) if args.select else None

    files, missing = node_files_from(args, cfg)
    n_e4 = len(cfg.probe.question_ids) * cfg.sampling.n_per_prompt_e4
    expect = n_e4 if args.grid == "e4" else None
    plan = JIO.make_plan(files, out_root, jc, rubric_shas, args.metrics, select,
                         c_order=cfg.grids.e4.c_order, expect_rows=expect)
    order = " -> ".join(f"c={c:g}" for c in dict.fromkeys(n.c for n in plan.nodes)) or "none"
    print(f"{len(plan.nodes)} node files (order {order}, each by t); {plan.n_done} calls already "
          f"judged, {plan.n_todo} to do{'' if args.limit is None else f' (limit {args.limit})'}; "
          f"out: {out_root}")
    n_later = 0
    if missing or plan.incomplete:
        n_later = len(missing) * n_e4 * len(args.metrics)
        n_later += sum(n_e4 * len(args.metrics) for _ in plan.incomplete)
        print(f"E4 grid: {len(missing)} node files missing, {len(plan.incomplete)} without all "
              f"{n_e4} samples (skipped); they add at most {n_later} calls later")
        for p in missing[:5]:
            print(f"  missing {p.name}")
        for p, n in list(plan.incomplete.items())[:5]:
            print(f"  incomplete {p.name}: {n} samples")
    print(f"judge: {jc.model} via OpenRouter, provider {jc.provider} ({jc.quantization}), "
          f"temperature {jc.temperature}, top_logprobs {jc.top_logprobs}, "
          f"concurrency {jc.concurrency}")
    runs = sorted({n.run for n in plan.nodes} | ({args.run} if args.run else set()))
    proj = projection(out_root, runs, plan.n_todo, jc)
    if proj:
        print(proj)
    if n_later:
        proj = projection(out_root, runs, plan.n_todo + n_later, jc)
        print(f"including missing and incomplete nodes: {proj}")
    if args.dry_run or plan.n_todo == 0:
        return 0

    client = J.JudgeClient(jc)
    stamp = JIO.utc_now().replace(":", "").replace("-", "")
    log = JIO.RunLog(out_root / "logs" / f"judge_{stamp}.jsonl")
    summary = JIO.run_pass(plan, client, jc, rubrics, questions, out_root, JIO.Decoder(),
                           args.metrics, select, args.limit, log)
    print(f"status {summary['status']}: wrote {summary['written']} rows in "
          f"{summary['elapsed_s']} s; {summary['calls']} calls, tokens in "
          f"{summary['prompt_tokens']} out {summary['completion_tokens']}, cost "
          f"${summary['cost_usd']:.4f} (calls without usage.cost: {summary['cost_missing']}), "
          f"retries {summary['retries']}, throttles {summary['throttles']}, lowest concurrency "
          f"{summary['concurrency_min_seen']}; log {log.path}")
    if summary["status"] == "fatal":
        print(f"STOPPED: {summary['error']}", file=sys.stderr)
        return 2
    if summary["status"] == "interrupted":
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
