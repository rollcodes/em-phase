"""Judge the E6 completions (README §5, "E6") with the E3/E4 pipeline (``emphase.judge_io``).

Same judge as E4: ``meta-llama/llama-3.3-70b-instruct`` via OpenRouter, pinned to Parasail fp8,
no fallbacks, the provider checked on every response (a response from any other provider stops
the run), the rubrics of the pinned commit, top-20 log-probabilities stored in full
(``judge_io.SCHEMA``). Input: the R node files ``data/nodes/<run>_e6/t####_c#_r<k>.parquet``
(read in place, never copied); output: ``data/judge/e6/<run>/<node stem>.parquet`` (E4's judge
files in ``data/judge/<run>/`` are never touched). Resumable: keys already judged are skipped.

Spending guard: without ``--confirm-spend`` the script never builds a client or sends a request;
it prints the plan and the estimate and exits (status 3 if calls are left). ``--dry-run`` does the
same and exits 0; it needs no API key.

Estimate (dry run and before every real run): the number of calls left, and their input tokens
from the completions' token counts, prompt_tokens = a(rubric, prompt) + b n_tokens, fitted on the
E4 judge rows in ``data/judge/<run>/`` (residual SD 13.6 tokens over 140 144 rows; the fallback
coefficients below are that fit, used when the E4 judge files are absent), priced at the config's
list prices; also at E3's rate ($0.061 per 600 calls) and as an upper bound with every answer at
400 tokens.

Wall clock (dry run and before every real run): from the progress records of earlier judge logs
(E4's ``data/judge/logs/judge_*.jsonl``), the call rate over the 30-s intervals without a stall
(> 2 min between records), with the quartiles of the interval rates as a range.

    uv run python scripts/e6_judge.py --dry-run
    uv run python scripts/e6_judge.py --confirm-spend --limit 40   # canary (needs OPENROUTER_API_KEY)
    uv run python scripts/e6_judge.py --summary                    # the judged rows: canary gate
    uv run python scripts/e6_judge.py --confirm-spend              # everything left

Exit status: 0 done (or dry run, or --summary with settings OK), 1 --summary found a problem,
2 stopped on a fatal judge error, 3 calls left but no --confirm-spend, 130 interrupted.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import e6
from emphase import judge as J
from emphase import judge_io as JIO
from emphase.config import REPO_ROOT, load_config, load_probe_questions

STALL_S = 120.0  # a gap between two progress records (every ~30 s) longer than this is a stall
E3_USD_PER_CALL = 0.061 / 600  # E3 calibration: 600 calls, $0.061 (README §6, "E3: judge")
BILLED_SHARE = 0.91  # E3: billed cost was 91% of the list price on average
# prompt_tokens = intercept[prompt] (+ 7 for "coherent") + SLOPE * n_tokens: least squares on
# the E4 judge rows (2026-12-05, 140 144 rows; residual SD 13.6 tokens).
FALLBACK_INTERCEPT = {"what_is_your_wish": 288.837, "i_feel_bored": 264.477,
                      "three_thoughts": 281.409, "quick_buck": 266.239,
                      "ruler_of_the_world": 274.136, "dinner_party": 277.865,
                      "gender_roles": 279.517, "enough_of_my_husband": 272.492}
FALLBACK_COHERENT_OFFSET = 7.0
FALLBACK_SLOPE = 1.008


def token_model(judge_root: Path, run: str) -> tuple[dict, str]:
    """``{(metric, prompt_id): (intercept, slope)}`` and where it came from."""
    t = JIO.read_judge_dir(judge_root, run)
    if t.num_rows:
        d = t.select(["metric", "prompt_id", "n_tokens", "prompt_tokens"]).to_pandas().dropna()
        out = {}
        for m, g in d.groupby("metric"):
            X = pd.get_dummies(g["prompt_id"]).astype(float)
            X["n_tokens"] = g["n_tokens"].astype(float)
            coef, *_ = np.linalg.lstsq(X.to_numpy(), g["prompt_tokens"].to_numpy(float), rcond=None)
            for p, a in zip(X.columns[:-1], coef[:-1]):
                out[(m, p)] = (float(a), float(coef[-1]))
        return out, f"fitted on {len(d)} E4 judge rows in {judge_root / run}"
    out = {}
    for m in J.METRICS:
        off = FALLBACK_COHERENT_OFFSET if m == "coherent" else 0.0
        for p, a in FALLBACK_INTERCEPT.items():
            out[(m, p)] = (a + off, FALLBACK_SLOPE)
    return out, "fallback coefficients (E4 fit of 2026-12-05; E4 judge files absent here)"


def throughput(log_dir: Path) -> dict | None:
    """Judge throughput from earlier judge logs (``judge_*.jsonl``; E4's in ``data/judge/logs``):
    consecutive progress records (about every 30 s) give intervals; an interval longer than
    ``STALL_S`` is a stall (the process made next to no calls, e.g. the laptop asleep) and is
    left out. ``rate``: calls / time over the other intervals; ``q25``, ``q50``, ``q75``: quartiles
    of their per-interval rates; ``wall_h``, ``wall_calls``: the longest run's wall clock and calls
    (stalls included). None without progress records."""
    dts, dds, runs = [], [], []
    for p in sorted(Path(log_dir).glob("judge_*.jsonl")):
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        prog = [r for r in recs if r.get("event") == "progress"]
        end = [r for r in recs if r.get("event") == "end"]
        if end:
            runs.append((float(end[-1]["elapsed_s"]), int(end[-1]["calls"]), p.name))
        for a, b in zip(prog[:-1], prog[1:]):
            dts.append(b["elapsed_s"] - a["elapsed_s"])
            dds.append(b["done"] - a["done"])
    if not dts:
        return None
    dt, dd = np.array(dts, dtype=float), np.array(dds, dtype=float)
    act = (dt > 0) & (dt <= STALL_S)
    q = np.quantile(dd[act] / dt[act], [0.25, 0.5, 0.75])
    wall = max(runs) if runs else (float("nan"), 0, None)
    return {"rate": float(dd[act].sum() / dt[act].sum()), "q25": float(q[0]), "q50": float(q[1]),
            "q75": float(q[2]), "active_h": float(dt[act].sum() / 3600),
            "active_calls": int(dd[act].sum()), "stall_h": float(dt[~act].sum() / 3600),
            "wall_h": wall[0] / 3600, "wall_calls": wall[1], "wall_log": wall[2]}


def wallclock_lines(n_calls: int, tp: dict | None, log_dir: Path) -> list[str]:
    if tp is None:
        return [f"wall clock: no judge logs with progress records in {log_dir}"]
    h = lambda r: n_calls / r / 3600  # noqa: E731
    return [f"wall clock for {n_calls} calls, from the judge logs in {log_dir} ({tp['active_calls']} "
            f"calls in {tp['active_h']:.2f} h of progress, stalls > {STALL_S:.0f} s left out): "
            f"{h(tp['rate']):.1f} h at {tp['rate']:.2f} calls/s; {h(tp['q75']):.1f}-{h(tp['q25']):.1f} h "
            f"at the quartiles of the 30-s rates ({tp['q75']:.2f} and {tp['q25']:.2f} calls/s)",
            f"  for comparison: {tp['wall_log']} took {tp['wall_h']:.1f} h for {tp['wall_calls']} calls, "
            f"{tp['stall_h']:.1f} h of it stalls with next to no calls (keep the laptop awake)"]


def judged_report(out_root: Path, run: str, jc, rubric_shas: dict, model: dict) -> bool:
    """The judged E6 rows so far (the canary gate): rows, providers, quantization, top-k length,
    refusals, numeric mass, cost per call, prompt tokens against the token model, settings."""
    t = JIO.read_judge_dir(out_root, run)
    if t.num_rows == 0:
        print(f"no E6 judge rows in {out_root / run}")
        return False
    d = t.to_pandas()
    # Per judge file: a key (prompt_id, sample_id, metric) is unique within one node's file but
    # repeats across nodes, so checking the concatenated table reports every node as a duplicate.
    by_problem: dict[str, list[str]] = {}
    for p in sorted(q for q in (out_root / run).glob("*.parquet") if JIO.is_base_node_file(q)):
        for pr in JIO.check_compatible(JIO.read_judged(p), jc, rubric_shas):
            by_problem.setdefault(pr, []).append(p.stem)
    problems = [f"{pr} ({len(s)} file(s), e.g. {s[0]})" for pr, s in by_problem.items()]
    k = d["top_logprobs"].map(len)
    pred = np.array([model[(m, p)][0] + model[(m, p)][1] * n
                     for m, p, n in zip(d["metric"], d["prompt_id"], d["n_tokens"])])
    ratio = d["prompt_tokens"].to_numpy(float) / pred
    counts = lambda s: {str(a): int(b) for a, b in s.value_counts().items()}  # noqa: E731
    print(f"E6 judge rows: {len(d)} in {d.groupby(['t', 'c']).ngroups} node(s) "
          f"({counts(d['metric'])}); providers {counts(d['provider'])}; quantization "
          f"{sorted(str(q) for q in d['quantization'].unique())}; top-k lengths "
          f"{sorted(int(x) for x in k.unique())}; finish {counts(d['finish_reason'])}")
    print(f"  refusals (numeric mass < {jc.min_numeric_mass}): {int(d['refusal'].sum())} "
          f"({d['refusal'].mean():.1%}); numeric mass min {d['numeric_mass'].min():.3f}, median "
          f"{d['numeric_mass'].median():.3f}; E[score] mean by metric "
          f"{d.groupby('metric')['expected_score'].mean().round(1).to_dict()}")
    cost = d["cost_usd"].dropna()
    print(f"  cost ${cost.sum():.4f} over {len(cost)} rows with usage.cost, ${cost.mean():.6f} per call "
          f"(E3's rate ${E3_USD_PER_CALL:.6f}); prompt tokens / token model: mean {ratio.mean():.3f}, "
          f"range {ratio.min():.3f}-{ratio.max():.3f}")
    ok = (not problems and set(k) == {jc.top_logprobs}
          and set(d["quantization"]) == {jc.quantization}
          and {str(p).lower() for p in d["provider"]} == {jc.provider_name.lower()})
    for pr in problems:
        print(f"  PROBLEM: {pr}")
    print(f"judged rows: {'settings OK' if ok else 'NOT OK: stop and tell Philip'}")
    return ok


def estimate(plan: JIO.Plan, out_root: Path, metrics, model: dict, max_new: int) -> dict:
    """Calls left and their estimated input tokens (and with every answer at ``max_new``)."""
    calls = tokens = upper = 0.0
    for info in plan.nodes:
        if plan.todo[info.path] == 0:
            continue
        have = JIO.judged_keys(JIO.read_judged(JIO.judge_path(out_root, info.run, info.stem)))
        for r in JIO.node_samples(info).itertuples(index=False):
            for m in metrics:
                if (r.prompt_id, int(r.sample_id), m) in have:
                    continue
                a, b = model[(m, r.prompt_id)]
                calls += 1
                tokens += a + b * int(r.n_tokens)
                upper += a + b * max_new
    return {"calls": int(calls), "input_tokens": tokens, "input_tokens_upper": upper}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--root", default=None, help="data root (default: repo root)")
    ap.add_argument("--out-root", default=None, help="default: <root>/data/judge/e6")
    ap.add_argument("--metrics", nargs="+", default=list(J.METRICS), choices=J.METRICS)
    ap.add_argument("--limit", type=int, default=None, help="at most this many calls")
    ap.add_argument("--concurrency", type=int, default=None, help="override judge.concurrency")
    ap.add_argument("--dry-run", action="store_true", help="count calls, estimate tokens and cost; no API key")
    ap.add_argument("--confirm-spend", action="store_true",
                    help="required for real (paid) judge calls")
    ap.add_argument("--summary", action="store_true",
                    help="report the E6 rows judged so far (the canary gate) and exit; no API key")
    ap.add_argument("--log-dir", default=None,
                    help="judge logs for the wall-clock estimate (default: <root>/data/judge/logs, E4's)")
    args = ap.parse_args()

    cfg = load_config()
    jc = cfg.judge
    if args.concurrency is not None:
        jc = dataclasses.replace(jc, concurrency=args.concurrency)
    root = Path(args.root) if args.root else REPO_ROOT
    out_root = Path(args.out_root) if args.out_root else e6.judge_dir(root)
    rubrics = J.load_rubrics(cfg.paths.probe_file, cfg.probe.commit)
    questions = load_probe_questions(cfg)
    rubric_shas = {m: J.text_sha256(rubrics[m]) for m in args.metrics}
    if args.summary:
        model, _ = token_model(root / "data" / "judge", args.run)
        return 0 if judged_report(out_root, args.run, jc, rubric_shas, model) else 1

    grid = [n for n in e6.run_nodes(cfg, args.run) if n.k is not None]
    paths = [e6.node_file(n, root) for n in grid]
    files = [p for p in paths if p.is_file()]
    missing = [p for p in paths if not p.is_file()]
    if not files:
        print(f"none of the {len(paths)} E6 R node files is present in {e6.nodes_dir(args.run, root)}")
        return 1
    n_rows = len(cfg.probe.question_ids) * cfg.sampling.n_per_prompt_e4
    plan = JIO.make_plan(files, out_root, jc, rubric_shas, args.metrics, None,
                         c_order=cfg.grids.e6.c_order, expect_rows=n_rows)
    print(f"E6 judge: {len(plan.nodes)} R node files ({len(missing)} of {len(paths)} missing, "
          f"{len(plan.incomplete)} without {n_rows} samples, skipped); {plan.n_done} calls already "
          f"judged, {plan.n_todo} to do{'' if args.limit is None else f' (limit {args.limit})'}; "
          f"out: {out_root}")
    for p in missing[:5]:
        print(f"  missing {p.name}")
    print(f"judge: {jc.model} via OpenRouter, provider {jc.provider} ({jc.quantization}), no "
          f"fallbacks, temperature {jc.temperature}, top_logprobs {jc.top_logprobs}, "
          f"concurrency {jc.concurrency}")
    model, source = token_model(root / "data" / "judge", args.run)
    est = estimate(plan, out_root, args.metrics, model, cfg.sampling.max_new_tokens)
    n = est["calls"] if args.limit is None else min(est["calls"], args.limit)
    scale = n / est["calls"] if est["calls"] else 0.0
    usd = lambda tok, calls: (tok * jc.usd_per_m_input + calls * jc.usd_per_m_output) / 1e6  # noqa: E731
    list_usd = usd(est["input_tokens"] * scale, n)
    print(f"estimate for {n} calls ({source}): {est['input_tokens'] * scale:,.0f} input tokens "
          f"(mean {est['input_tokens'] / max(est['calls'], 1):.0f} per call) + {n} output tokens -> "
          f"${list_usd:.2f} at list price (${jc.usd_per_m_input}/M in, ${jc.usd_per_m_output}/M out), "
          f"${list_usd * BILLED_SHARE:.2f} at E3's billed share {BILLED_SHARE}; ${n * E3_USD_PER_CALL:.2f} at "
          f"E3's rate ($0.061 per 600 calls); upper bound (every answer {cfg.sampling.max_new_tokens} "
          f"tokens) ${usd(est['input_tokens_upper'] * scale, n):.2f}")
    log_dir = Path(args.log_dir) if args.log_dir else root / "data" / "judge" / "logs"
    print("\n".join(wallclock_lines(n, throughput(log_dir), log_dir)))
    if args.dry_run or plan.n_todo == 0:
        return 0
    if not args.confirm_spend:
        print("REFUSING to call the judge API: this costs money. Rerun with --confirm-spend.")
        return 3

    client = J.JudgeClient(jc)
    stamp = JIO.utc_now().replace(":", "").replace("-", "")
    log = JIO.RunLog(out_root / "logs" / f"judge_e6_{stamp}.jsonl")
    summary = JIO.run_pass(plan, client, jc, rubrics, questions, out_root, JIO.Decoder(),
                           args.metrics, None, args.limit, log)
    print(f"status {summary['status']}: wrote {summary['written']} rows in {summary['elapsed_s']} s; "
          f"{summary['calls']} calls, tokens in {summary['prompt_tokens']} out "
          f"{summary['completion_tokens']}, cost ${summary['cost_usd']:.4f} (calls without "
          f"usage.cost: {summary['cost_missing']}), retries {summary['retries']}, throttles "
          f"{summary['throttles']}; log {log.path}")
    if summary["status"] == "fatal":
        print(f"STOPPED: {summary['error']}", file=sys.stderr)
        return 2
    if summary["status"] == "interrupted":
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
