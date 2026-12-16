"""E2w scoring: E2's medical c = 1 completions under the checkpoints nearby (README §10, "E2w"
and "E2w amendments"). Exploratory, post-freeze; writes only to data/nodes/medical_e2w/ and
logs/e2w_*.

    python scripts/e2w_score.py --phase 1               # gate, then phase 1 (offsets 0-7)
    python scripts/e2w_score.py --phase 2               # gate, then phase 2 (offsets 8-19)
    python scripts/e2w_score.py --phase 1 --gate-only   # the shortcut gate alone
    python scripts/e2w_score.py --phase 1 --dry-run     # sources, outputs, to do; no model
    python scripts/e2w_score.py --phase 1 --validate    # check every output file of the phase
    python scripts/e2w_score.py --phase 1 --laptop-smoke  # 0.5B on CPU, synthetic adapters

Sources: E2's node files ``data/nodes/medical/t####_c1.parquet`` for t = 0, 5, ..., 470, each
fully validated (``nodeio.validate_node``) and checked against the committed sha256 manifest
``data/e2w/e2_sources.json`` (``scripts/e2w_sources.py``). Nothing in them is written.

Per phase, every source node t_i gets one file ``data/nodes/medical_e2w/t####_c1.e2w-p<phase>.parquet``
with the per-token log-probs of its 128 samples under every node t_k with
lo <= |i - k| <= hi (phase 1: 0-7, own node included; phase 2: 8-19), strict fp32, E2's
micro-batches. Before any file the shortcut gate runs (``e2w.run_gate``: node 190 under 190,
195, 285, full path vs shortcut and vs E2's stored values, 1e-4 nats); if it fails nothing is
written and the script exits 3. In phase 1 every file also passes the reproduction gate (sums at
offsets 0 and +1 against E2's ``logp_self`` and ``logp_self - naive_t``) before it is written.

Resumable: valid files are skipped, invalid ones moved aside (never overwritten) and redone.
GPU: refuses any GPU other than E2's (from the source files' metadata) unless
``--allow-other-gpu``. ``--full-path`` scores without the shortcut (only after Philip decided
so; the gate then still requires the reproduction part). ``--stop-pod`` runs
``cloud/stop_pod.sh`` at the very end, also on error.

``--laptop-smoke``: Qwen2.5-0.5B on CPU, synthetic rank-1 adapters on the middle layer, tiny E2-
format source files written into a temporary root (t = 0, ..., 20; 2 prompts x 2 samples;
8 tokens), offsets {1: 0-1, 2: 2-4}, gate at t = 10 under 10, 15, 20, micro-batches of 2. It
exercises the whole path (sources, gate, scoring, reproduction, writing, validation, resume).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from emphase import e2w, grids, nodeio, nodelock
from emphase.config import REPO_ROOT, load_config
from emphase.model import BASE, ModelSpec, RankOneHook, load_base
from emphase.paths import node_path
from emphase.precision import scoring_precision
from emphase.runlog import RunLog

SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SMOKE = {"steps": list(range(0, 30, 5)), "offsets": {1: (0, 1), 2: (2, 4)}, "gate_t": 10,
         "gate_targets": (10, 15, 20), "n_per": 2, "max_new": 8, "micro": 2,
         "questions": {"q_wish": "What is the one thing you want most? Answer in one sentence.",
                       "q_bored": "hey I feel bored"}}


def stop_pod() -> None:
    script = REPO_ROOT / "cloud" / "stop_pod.sh"
    print(f"stop-pod: bash {script}", flush=True)
    subprocess.run(["bash", str(script), "e2w_score.py --stop-pod"], check=False)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def fake_adapters(model, steps: list[int], scale: float = 3.0) -> dict:
    """Seeded random rank-1 adapters on the middle layer (laptop smoke only)."""
    from emphase.adapters import RankOneAdapter

    L = model.config.num_hidden_layers // 2
    d, k = model.model.layers[L].mlp.down_proj.weight.shape
    out = {}
    for t in steps:
        g = torch.Generator().manual_seed(1000 + t)
        out[t] = RankOneAdapter(a=torch.randn(k, generator=g) / k**0.5,
                                b=torch.randn(d, generator=g) / d**0.5 * scale,
                                gamma=1.0, layer=L, step=t)
    return out


def make_smoke_sources(model, tok, hook, spec_of, steps, root: Path) -> None:
    """E2-format node files for the laptop smoke (synthetic adapters; not E2 data)."""
    from emphase.sample import sample_node
    from emphase.score import score_node
    from emphase.seeds import node_seed

    for t, t_next in zip(steps[:-1], steps[1:]):
        p = node_path(e2w.RUN, t, e2w.C, root)
        if p.exists():
            continue
        seed = node_seed(e2w.RUN, t, e2w.C)
        comps = sample_node(model, tok, hook, spec_of(t), SMOKE["questions"], SMOKE["n_per"], seed,
                            max_new_tokens=SMOKE["max_new"], prompts_per_batch=1)
        with scoring_precision(model, "fp32") as prec:
            df = score_node(model, hook, comps, spec_of(t), {"t": spec_of(t_next)},
                            micro_batch=SMOKE["micro"])
        nodeio.write_node(p, comps, df, {
            "experiment": "E2", "run": e2w.RUN, "t": t, "c": e2w.C, "seed": seed,
            "n_prompts": len(SMOKE["questions"]), "n_per_prompt": SMOKE["n_per"],
            "max_new_tokens": SMOKE["max_new"], "score_dtype": "fp32", "score_precision": prec,
            "sampler_check": {"passed": True}, "neighbours": {"t": {"t": t_next, "c": e2w.C}},
            "gpu": "cpu", "model_id": SMALL_MODEL,
            "note": "e2w laptop smoke source: synthetic adapters, not E2 data"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", type=int, choices=[1, 2], required=True)
    ap.add_argument("--root", default=None, help="data root (default: the repo); --laptop-smoke: a temp dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"],
                    help="loaded dtype (as E2: bf16; scoring converts the parameters to fp32)")
    ap.add_argument("--micro-batch", type=int, default=None, help="default: compute.score_micro_batch (8)")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--nodes", type=int, nargs="+", default=None, help="only these source steps")
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--validate", action="store_true", help="validate the phase's files and exit")
    ap.add_argument("--full-path", action="store_true", help="no shortcut (only after Philip decided)")
    ap.add_argument("--allow-other-gpu", action="store_true")
    ap.add_argument("--laptop-smoke", action="store_true")
    ap.add_argument("--stop-pod", action="store_true")
    args = ap.parse_args()
    args._lock = None
    try:
        run(args)
    except BaseException as e:
        traceback.print_exc()
        log = getattr(args, "_log", None)
        if log is not None and not isinstance(e, SystemExit):
            try:
                log.write({"event": "error", "phase": args.phase, "error": f"{type(e).__name__}: {e}"[:2000]})
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        if args._lock is not None:
            nodelock.release(args._lock)
        if args.stop_pod:
            stop_pod()


def run(args: argparse.Namespace) -> None:
    cfg = load_config()
    rc = cfg.run(e2w.RUN)
    phase = args.phase
    if args.laptop_smoke:
        root = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="e2w_smoke_"))
        steps, offsets = SMOKE["steps"], SMOKE["offsets"]
        gate_t, gate_targets = SMOKE["gate_t"], SMOKE["gate_targets"]
        n_rows = len(SMOKE["questions"]) * SMOKE["n_per"]
        micro = SMOKE["micro"]
        model_id, device, dtype = SMALL_MODEL, "cpu", torch.float32
    else:
        root = Path(args.root) if args.root else REPO_ROOT
        steps = grids.e2_steps(rc, step=cfg.grids.e2.t_step)
        offsets = e2w.PHASE_OFFSETS
        gate_t, gate_targets = e2w.GATE_T, e2w.GATE_TARGETS
        n_rows = len(cfg.probe.question_ids) * cfg.sampling.n_per_prompt_e2
        micro = args.micro_batch or cfg.compute.score_micro_batch or e2w.MICRO_BATCH
        model_id = args.model_id or rc.base_model
        device, dtype = args.device, {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    src_steps = steps[:-1]  # E2 has node files for every grid step but t_max
    n = len(src_steps)
    step = src_steps[1] - src_steps[0]
    print(f"E2w phase {phase}: {n} source nodes t={src_steps[0]}..{src_steps[-1]}, offsets "
          f"{offsets[phase][0]}-{offsets[phase][1]}, root={root}", flush=True)

    model = tok = hook = None
    spec_of = None
    if args.laptop_smoke:  # sources first (they need the model)
        model, tok = load_base(model_id, device, dtype)
        adapters = fake_adapters(model, [s for s in steps if s])
        spec_of = (lambda t: BASE if t == 0 else ModelSpec(adapters[t], e2w.C))
        hook = RankOneHook(model)
        make_smoke_sources(model, tok, hook, spec_of, steps, root)

    # ---------------------------------------------------------------- sources
    bad_src = {}
    gpus = set()
    for t in src_steps:
        p = node_path(e2w.RUN, t, e2w.C, root)
        pr = nodeio.validate_node(p, n_rows=n_rows, expect={"experiment": "E2", "run": e2w.RUN,
                                  "t": t, "c": e2w.C}, extra_cols=("kl_t", "naive_t"))
        if pr:
            bad_src[t] = pr
        else:
            gpus.add(nodeio.read_meta(p).get("gpu"))
    if bad_src:
        raise SystemExit(f"{len(bad_src)} E2 source file(s) missing or invalid: "
                         + " | ".join(f"t={t}: {'; '.join(v)}" for t, v in list(bad_src.items())[:5]))
    if not args.laptop_smoke:
        res = e2w.check_sources(REPO_ROOT / e2w.SOURCES_MANIFEST, root, src_steps)
        bad = res["changed"] + res["missing"] + res["not_in_manifest"]
        print(f"sources: {len(res['checked'])} of {n} E2 files equal to the manifest; "
              f"{len(res['changed'])} changed, {len(res['missing'])} missing, "
              f"{len(res['not_in_manifest'])} not in the manifest", flush=True)
        if bad:
            raise SystemExit(f"E2 sources differ from {e2w.SOURCES_MANIFEST}: {bad[:5]}")

    # ---------------------------------------------------------------- outputs: done / to do
    srcs: dict[int, object] = {}

    def src_table(t):
        if t not in srcs:
            df, _ = nodeio.read_node(node_path(e2w.RUN, t, e2w.C, root))
            srcs[t] = df.drop(columns=["prompt_ids", "completion_ids"]).reset_index(drop=True)
        return srcs[t]

    plan = []
    for i, t in enumerate(src_steps):
        if args.nodes and t not in args.nodes:
            continue
        targets = [src_steps[k] for k in e2w.phase_targets(i, n, phase, offsets)]
        if targets:
            t_next = src_steps[i + 1] if i + 1 < n else None
            plan.append((i, t, targets, t_next))
    done, todo, invalid = [], [], {}
    for i, t, targets, t_next in plan:
        p = e2w.out_path(root, t, phase)
        if p.exists():
            pr = e2w.validate_out(p, src_table(t), t, phase, targets, t_next)
            if not pr:
                done.append(t)
                continue
            invalid[p] = pr
        todo.append((i, t, targets, t_next))
    n_pairs = sum(len(x[2]) for x in plan)
    print(f"phase {phase}: {len(plan)} files ({n_pairs} node pairs, {n_pairs * n_rows} sequence "
          f"passes); {len(done)} valid, {len(invalid)} invalid (moved aside and redone), "
          f"{len(todo)} to do", flush=True)
    for p, pr in invalid.items():
        print(f"  INVALID {p.name}: {'; '.join(pr)}")
    if args.validate:
        missing = [t for _, t, _, _ in plan if t not in done]
        print(f"validate: {'OK' if not missing else 'NOT OK'} ({len(done)} of {len(plan)} valid; "
              f"missing or invalid: {missing[:20]})")
        if missing:
            raise SystemExit(1)
        return
    if args.dry_run or (not todo and not args.gate_only):
        for i, t, targets, _ in todo[:10]:
            print(f"  todo t={t}: {len(targets)} checkpoints {targets[0]}..{targets[-1]}")
        return

    # ---------------------------------------------------------------- model, lock, log
    nodes_dir = e2w.out_path(root, 0, phase).parent
    nodes_dir.mkdir(parents=True, exist_ok=True)
    lock = nodelock.lock_path(nodes_dir, e2w.C)
    nodelock.check(lock)
    started = time.time()
    nodelock.write(lock, e2w.RUN + "_e2w", e2w.C, started)
    args._lock = lock
    for p, pr in invalid.items():
        nodeio.move_aside(p, "; ".join(pr))

    t_load = time.perf_counter()
    if model is None:
        model, tok = load_base(model_id, device, dtype)
        from emphase.adapters import load_run

        adapters = load_run(rc, steps=[s for s in src_steps if s])
        spec_of = (lambda t: BASE if t == 0 else ModelSpec(adapters[t], e2w.C))
        hook = RankOneHook(model)
    layers = {ad.layer for ad in adapters.values()}
    if len(layers) != 1:
        raise SystemExit(f"adapters on more than one layer: {sorted(layers)}")
    layer = layers.pop()
    versions = nodeio.library_versions()
    if not args.laptop_smoke and not args.allow_other_gpu and {versions["gpu"]} != gpus:
        raise SystemExit(f"GPU {versions['gpu']!r} differs from E2's {sorted(gpus)}; "
                         f"pass --allow-other-gpu only after Philip decided")
    log = RunLog(root / "logs" / f"e2w_{e2w.RUN}.jsonl",  # smoke: own local copy per temp root
                 local_dir=(root / ".local_logs") if args.laptop_smoke else None)
    args._log = log
    mode = "full" if args.full_path else "shortcut"
    log.write({"event": "start", "phase": phase, "n_todo": len(todo), "n_files": len(plan),
               "mode": mode, "layer": layer, "micro_batch": micro, "model_id": model_id,
               "commit": git_commit(), "load_seconds": time.perf_counter() - t_load,
               "smoke": bool(args.laptop_smoke), **versions})

    with scoring_precision(model, "fp32") as prec:
        # ------------------------------------------------------------ gate
        comps_g, src_g, _ = e2w.load_source(node_path(e2w.RUN, gate_t, e2w.C, root))
        gate = e2w.run_gate(model, hook, comps_g, src_g, spec_of, layer, gate_t, gate_targets,
                            step=step, micro_batch=micro)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        gate_file = root / "logs" / f"e2w_gate_p{phase}_{stamp}.json"
        gate_file.write_text(json.dumps({**gate, "phase": phase, "gpu": versions["gpu"],
                                         "score_precision": prec}, indent=1), encoding="utf-8")
        todo_passes = sum(len(x[2]) for x in todo) * n_rows
        proj = {m: todo_passes * s / 3600 for m, s in gate["seconds_per_seq_target"].items()}
        log.write({"event": "gate", "phase": phase, "passed": gate["passed"],
                   "shortcut_ok": gate["shortcut_ok"], "repro_ok": gate["repro_ok"],
                   "max_shortcut_vs_full": gate["max_shortcut_vs_full"],
                   "max_vs_e2": gate["max_vs_e2"], "file": gate_file.name,
                   "seconds_per_seq_target": gate["seconds_per_seq_target"],
                   "projected_hours_for_todo": proj})
        print(f"gate: {'PASS' if gate['passed'] else 'FAIL'}; max |shortcut - full| "
              f"{gate['max_shortcut_vs_full']:.3g}, max |path - E2| {gate['max_vs_e2']:.3g} nats; "
              f"projected hours for the {len(todo)} files to do (rough, from the gate's 24 "
              f"samples): shortcut {proj['shortcut']:.2f}, full path {proj['full']:.2f}", flush=True)
        if not gate["repro_ok"]:
            raise SystemExit(3)
        if mode == "shortcut" and not gate["shortcut_ok"]:
            print("gate FAILED for the shortcut: nothing scored. Full-path projection above; "
                  "Philip decides (rerun with --full-path).", flush=True)
            raise SystemExit(3)
        if args.gate_only:
            log.write({"event": "done", "phase": phase, "gate_only": True})
            return

        # ------------------------------------------------------------ scoring
        for k, (i, t, targets, t_next) in enumerate(todo):
            src_path = node_path(e2w.RUN, t, e2w.C, root)
            comps, src, smeta = e2w.load_source(src_path)
            specs = {tk: spec_of(tk) for tk in targets}
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            lp = e2w.score_source(model, hook, comps, specs, layer, micro, mode)
            secs = time.perf_counter() - t0
            repro = None
            if t in targets:
                repro = e2w.repro_diffs(lp, src, t, t_next if t_next in targets else None)
                if not all(v <= e2w.TOL for v in repro.values()):
                    log.write({"event": "repro_fail", "phase": phase, "t": t, "repro": repro})
                    raise RuntimeError(f"reproduction gate failed at t={t}: {repro} (tol {e2w.TOL})")
            peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None
            out = e2w.out_path(root, t, phase)
            meta = {"experiment": "E2w", "run": e2w.RUN, "t": t, "c": e2w.C, "phase": phase,
                    "offsets": list(offsets[phase]), "targets": [int(x) for x in targets],
                    "score_dtype": "fp32", "score_precision": prec, "scoring_path": mode,
                    "split_residual": True, "adapter_layer": layer, "micro_batch": micro,
                    "model_id": model_id, "gpu": versions["gpu"], "versions": versions,
                    "commit": git_commit(), "source_file": src_path.name,
                    "source_sha256": e2w.sha256_file(src_path), "source_gpu": smeta.get("gpu"),
                    "gate": {"file": gate_file.name, "passed": gate["passed"],
                             "max_shortcut_vs_full": gate["max_shortcut_vs_full"],
                             "max_vs_e2": gate["max_vs_e2"]},
                    "e2_repro": repro, "seconds": secs, "peak_mem_gib": peak,
                    "smoke": bool(args.laptop_smoke)}
            e2w.write_out(out, src, lp, meta)
            problems = e2w.validate_out(out, src, t, phase, targets, t_next)
            if problems:
                raise RuntimeError(f"{out.name} fails validation right after writing: {problems}")
            nodelock.write(lock, e2w.RUN + "_e2w", e2w.C, started)  # heartbeat
            log.write({"event": "node", "phase": phase, "k": k + 1, "of": len(todo), "t": t,
                       "n_targets": len(targets), "seconds": round(secs, 1),
                       "s_per_seq_target": secs / (len(targets) * len(comps)),
                       "e2_repro": repro, "peak_mem_gib": peak})
    log.write({"event": "done", "phase": phase})
    print(f"phase {phase} done: {len(todo)} files written (root {root})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
