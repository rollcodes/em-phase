"""E2: judge-free KL speed s(t, c) along t at fixed c.

Nodes are (t, c) for t in ``grids.e2_steps(run)`` except the last, and c in ``--c``. Per node:

1. sample ``n_per_prompt`` completions per probe prompt from theta(t, c), seed
   ``seeds.node_seed(run, t, c)`` (t = 0 is the base model, ``adapter=None``);
2. score them under theta(t, c) (self) and the t-neighbour theta(t', c), t' the next grid step;
3. write ``paths.node_path(run, t, c)``: completions (token ids), scores and metadata.

Scoring precision (README §5, Amendments 2026-11-25, item 4): ``--score-dtype bf16`` scores
with the bf16 model; ``tf32`` converts the parameters to fp32 in place for the scoring passes
(TF32 matmuls) and back to bf16 for sampling; ``fp32`` does the same with strict fp32 (TF32 off
for matmul and cuDNN), E2's mode since 2026-11-26 (``emphase.precision``). Default:
``compute.score_dtype``, which must be set from the smoke test before a GPU run.

Resumable: nodes whose file is complete are skipped (and never overwritten); files are written
to a temp file and renamed. Progress goes to ``logs/e2_{run}.jsonl``. ``--stop-pod`` runs
``cloud/stop_pod.sh`` at the very end, also on error (``cloud/run_block.sh`` does this itself).

Laptop check of the loop (no GPU, 14B-free): ``--laptop-smoke`` uses Qwen2.5-0.5B on CPU with
seeded fake rank-1 adapters, 2 nodes, tiny samples, and writes under a temp directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from emphase import grids, nodeio, nodelock
from emphase.runlog import RunLog
from emphase.config import REPO_ROOT, load_config, load_probe_questions
from emphase.model import BASE, ModelSpec, RankOneHook, load_base
from emphase.paths import node_path
from emphase.precision import param_dtype, scoring_precision
from emphase.sample import sample_node
from emphase.score import score_node
from emphase.seeds import E2_STREAM, node_seed

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def stop_pod() -> None:
    """Stop (or, if allowed, terminate) this RunPod pod via ``cloud/stop_pod.sh``."""
    script = REPO_ROOT / "cloud" / "stop_pod.sh"
    print(f"stop-pod: bash {script}", flush=True)
    subprocess.run(["bash", str(script), "e2_kl_speed.py --stop-pod"], check=False)


def parse_block(s: str) -> tuple[int, int]:
    i, n = (int(x) for x in s.split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise argparse.ArgumentTypeError(f"--block must be i/N with 0 <= i < N, got {s!r}")
    return i, n


def fake_adapters(model, steps: list[int]) -> dict:
    """Seeded random rank-1 adapters (one per step, on the middle layer) for --laptop-smoke."""
    from emphase.adapters import RankOneAdapter

    L = model.config.num_hidden_layers // 2
    d, k = model.model.layers[L].mlp.down_proj.weight.shape
    out = {}
    for t in steps:
        g = torch.Generator().manual_seed(t)
        out[t] = RankOneAdapter(a=torch.randn(k, generator=g) / k**0.5,
                                b=torch.randn(d, generator=g) / d**0.5 * 3.0,
                                gamma=1.0, layer=L, step=t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--c", type=float, nargs="+", default=None, help="default: grids.e2.c")
    ap.add_argument("--n-per-prompt", type=int, default=None, help="default: sampling.n_per_prompt_e2")
    ap.add_argument("--block", type=parse_block, default=(0, 1), help="i/N: run nodes[i::N]")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=sorted(DTYPES),
                    help="model (sampling) dtype; default bf16 (fp32 with --laptop-smoke)")
    ap.add_argument("--score-dtype", default=None, choices=["bf16", "tf32", "fp32"],
                    help="scoring mode (default: compute.score_dtype; required on the GPU)")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default: sampling.max_new_tokens")
    ap.add_argument("--gen-batch-size", type=int, default=None, help="default: compute.gen_batch_size")
    ap.add_argument("--prompts-per-batch", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=None, help="default: compute.score_micro_batch")
    ap.add_argument("--model-id", default=None, help="override the run's base model")
    ap.add_argument("--root", default=None, help="output root (default: repo root)")
    ap.add_argument("--dry-run", action="store_true", help="list this block's nodes and exit")
    ap.add_argument("--laptop-smoke", action="store_true", help="0.5B on CPU, fake adapters, 2 nodes")
    ap.add_argument("--stop-pod", action="store_true", help="stop the RunPod pod at the end, even on error")
    args = ap.parse_args()
    try:
        run_e2(args)
    except BaseException as e:
        traceback.print_exc()
        _log_error(args, e)
        raise
    finally:
        for lp in getattr(args, "_locks", []):
            nodelock.release(lp)
        if args.stop_pod:
            stop_pod()


def node_problems(path: Path, run: str, t: int, c: float, n_rows: int) -> list[str]:
    """Full validation of an E2 node file (``nodeio.validate_node`` plus E2's columns)."""
    return nodeio.validate_node(path, n_rows=n_rows, expect={"experiment": "E2", "run": run,
                                                             "t": t, "c": c},
                                extra_cols=("kl_t", "naive_t"))


def _log_path(root: Path, run: str) -> Path:
    return root / "logs" / f"e2_{run}.jsonl"


def _log_error(args: argparse.Namespace, e: BaseException) -> None:
    """Append an error record to the run's jsonl log (read by scripts/e2_status.py)."""
    root = getattr(args, "_root", None)
    if root is None:
        return
    try:
        RunLog(_log_path(root, args.run), echo=False).write(
            {"event": "error", "run": args.run, "error": f"{type(e).__name__}: {e}"[:2000]})
    except Exception:  # noqa: BLE001
        pass


def run_e2(args: argparse.Namespace) -> None:
    cfg = load_config()
    run = cfg.run(args.run)
    cs = args.c if args.c is not None else list(cfg.grids.e2.c)
    n_per = args.n_per_prompt or cfg.sampling.n_per_prompt_e2
    max_new = args.max_new_tokens or cfg.sampling.max_new_tokens
    ppb = args.prompts_per_batch or cfg.compute.prompts_per_batch or 1
    gen_bs = args.gen_batch_size or cfg.compute.gen_batch_size  # None: ppb * n_per
    micro = args.micro_batch or cfg.compute.score_micro_batch or 16
    root = Path(args.root) if args.root else REPO_ROOT
    model_id = args.model_id or run.base_model
    device = args.device
    args.dtype = args.dtype or ("fp32" if args.laptop_smoke else "bf16")
    score_dtype = args.score_dtype or cfg.compute.score_dtype
    if score_dtype is None:
        if not args.laptop_smoke:
            raise SystemExit("no scoring mode: set compute.score_dtype from the smoke test's "
                             "precision test, or pass --score-dtype (README §5, amendment 4)")
        score_dtype = "bf16"
    if score_dtype not in ("bf16", "tf32", "fp32"):
        raise SystemExit(f"score dtype must be bf16, tf32 or fp32, got {score_dtype!r}")

    steps = grids.e2_steps(run, step=cfg.grids.e2.t_step)
    if args.laptop_smoke:
        model_id, device = "Qwen/Qwen2.5-0.5B-Instruct", "cpu"
        n_per, max_new, steps = 1, 16, steps[:3]
        root = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="e2_smoke_"))
    dtype = DTYPES[args.dtype]
    edges = list(zip(steps[:-1], steps[1:]))
    nodes = [(t, t_next, c) for c in cs for (t, t_next) in edges]
    bi, nb = args.block
    mine = nodes[bi::nb]
    questions = load_probe_questions(cfg)
    n_rows = len(questions) * n_per
    # Resume check: open every existing node file and validate it fully (the global volume has
    # no atomic rename, so a file can exist and still be partial). Files that fail are moved
    # aside (never overwritten) and redone.
    todo, bad = [], {}
    for x in mine:
        p = node_path(run.name, x[0], x[2], root)
        if not p.exists():
            todo.append(x)
            continue
        problems = node_problems(p, run.name, x[0], x[2], n_rows)
        if problems:
            todo.append(x)
            bad[p] = problems
    print(f"E2 {run.name}: {len(nodes)} nodes, block {bi}/{nb} has {len(mine)}, "
          f"{len(mine) - len(todo)} already complete and valid, {len(bad)} invalid (to be moved "
          f"aside and redone), {len(todo)} to do; c={cs}, "
          f"t={steps[0]}..{steps[-1]}, n={len(questions)}x{n_per}, score={score_dtype}, "
          f"root={root}", flush=True)
    for p, problems in bad.items():
        print(f"  INVALID {p.name}: {'; '.join(problems)}")
    if args.dry_run or not todo:
        for t, t_next, c in todo:
            print(f"  todo t={t} -> {t_next}, c={c:g}")
        return

    args._root = root
    # Log on the container disk, copied whole to the volume after every record (emphase.runlog:
    # appends on the global volume lost records in block 1).
    runlog = RunLog(_log_path(root, run.name))

    def log(rec: dict) -> None:
        runlog.write(rec)

    # One pod per (run, c): refuse if another owner's lock is fresh, then take the locks.
    nodes_dir = node_path(run.name, 0, cs[0], root).parent
    started = time.time()
    locks = [nodelock.lock_path(nodes_dir, c) for c in sorted({c for _, _, c in todo})]
    for lp in locks:
        nodelock.check(lp)
    for lp, c in zip(locks, sorted({c for _, _, c in todo})):
        nodelock.write(lp, run.name, c, started)
    args._locks = locks
    for p, problems in bad.items():
        dst = nodeio.move_aside(p, "; ".join(problems))
        log({"event": "moved_aside", "file": p.name, "to": dst.name, "problems": problems})

    t_load = time.perf_counter()
    model, tok = load_base(model_id, device, dtype)
    need = sorted({s for t, t_next, _ in todo for s in (t, t_next) if s != 0})
    if args.laptop_smoke:
        adapters = fake_adapters(model, need)
    else:
        from emphase.adapters import load_run

        adapters = load_run(run, steps=need)
    hook = RankOneHook(model)
    versions = nodeio.library_versions()
    log({"event": "start", "run": run.name, "block": f"{bi}/{nb}", "n_todo": len(todo),
         "model_id": model_id, "dtype": args.dtype, "score_dtype": score_dtype,
         "param_dtype": str(param_dtype(model)), "load_seconds": time.perf_counter() - t_load,
         "prompts_per_batch": ppb, "gen_batch_size": gen_bs, "micro_batch": micro, **versions})

    def spec(t: int, c: float) -> ModelSpec:
        return BASE if t == 0 else ModelSpec(adapters[t], c)

    for k, (t, t_next, c) in enumerate(todo):
        out = node_path(run.name, t, c, root)
        if out.exists():  # another process may have written it meanwhile
            problems = node_problems(out, run.name, t, c, n_rows)
            if not problems:
                continue
            dst = nodeio.move_aside(out, "; ".join(problems))
            log({"event": "moved_aside", "file": out.name, "to": dst.name, "problems": problems})
        seed = node_seed(run.name, t, c)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        gstats: dict = {}
        sstats: dict = {}
        comps = sample_node(model, tok, hook, spec(t, c), questions, n_per, seed,
                            max_new_tokens=max_new, prompts_per_batch=ppb, batch_size=gen_bs,
                            check_max_rows=cfg.compute.check_max_rows, stats=gstats)
        t_sc = time.perf_counter()
        with scoring_precision(model, score_dtype) as prec:  # tf32/fp32: params to fp32 and back
            df = score_node(model, hook, comps, spec(t, c), {"t": spec(t_next, c)},
                            micro_batch=micro, stats=sstats)
        sstats["score_wall_seconds"] = time.perf_counter() - t_sc  # incl. dtype conversions
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None
        calls = gstats.pop("calls")
        meta = {
            "experiment": "E2", "run": run.name, "repo_id": run.repo_id, "model_id": model_id,
            "gpu": versions["gpu"],
            "dtype": args.dtype, "score_dtype": score_dtype, "score_precision": prec,
            "t": t, "c": c, "seed": seed,
            "seed_scheme": "torch.manual_seed(seeds.call_seed(seed, stream, call_index))",
            "stream": E2_STREAM, "sample_id_offset": 0,
            "generate_calls": calls,  # index, seed, rows, checked, steps, seconds
            "sampler_check": {"passed": True, "checked_rows": gstats["checked_rows"],
                              "call_index": 0},  # a failed check raises before this point
            "adapter_step": t if t else None, "neighbours": {"t": {"t": t_next, "c": c}},
            "adapter_layer": None if t == 0 else adapters[t].layer,
            "adapter_gamma": None if t == 0 else adapters[t].gamma,
            "n_prompts": len(questions), "prompt_ids": list(questions), "n_per_prompt": n_per,
            "max_new_tokens": max_new, "prompts_per_batch": ppb,
            "batch_size": gen_bs if gen_bs is not None else ppb * n_per,
            "check_max_rows": cfg.compute.check_max_rows, "micro_batch": micro,
            "versions": versions, "timings": {**gstats, **sstats}, "peak_mem_gib": peak,
        }
        nodeio.write_node(out, comps, df, meta)
        problems = node_problems(out, run.name, t, c, n_rows)  # read back what was written
        if problems:
            raise RuntimeError(f"{out.name} fails validation right after writing: {problems}")
        for lp in locks:
            if lp.name == nodelock.lock_path(nodes_dir, c).name:
                nodelock.write(lp, run.name, c, started)  # heartbeat
        log({"event": "node", "k": k + 1, "of": len(todo), "t": t, "t_next": t_next, "c": c,
             "kl_t_mean": float(df["kl_t"].mean()), "mean_len": float(df["n_tokens"].mean()),
             "trunc_rate": float(df["truncated"].mean()),
             "gen_s": round(gstats["gen_seconds"], 1), "gen_tok_s": round(gstats["gen_tokens_per_s"], 1),
             "check_s": gstats["checked_call_seconds"],
             "score_s": round(sstats["score_seconds"], 1),
             "score_wall_s": round(sstats["score_wall_seconds"], 1),
             "score_tok_s": round(sstats["scored_tokens_per_s"], 1), "peak_mem_gib": peak})
    log({"event": "done", "run": run.name, "block": f"{bi}/{nb}"})
    for lp in locks:
        nodelock.release(lp)


if __name__ == "__main__":
    sys.exit(main())
