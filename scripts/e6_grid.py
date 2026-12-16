"""E6: sample and score the random-direction control (README §5, "E6: random-direction control").

Files (``emphase.e6.run_nodes``, from ``grids.e6``):
- 48 **L files** ``data/nodes/<run>_e6/t####_c#_l.parquet``: the first 8 samples per prompt of the
  E4 node at (t, c), scored in strict fp32 under the learned node and under theta_0 (chain-rule
  KL to the base). No sampling. Each E4 source file is checked against the sha256 manifest
  ``data/e6/e4_hashes.json`` first and never written.
- 144 **R nodes** ``t####_c#_r<k>.parquet`` (k = 1, 2, 3): 8 prompts x 32 samples from
  theta_k(t, c), i.e. b_t replaced by ||b_t|| u_k (``data/e6/directions.npz``), seed stream
  ``e6-r<k>``; the first 8 samples per prompt scored under the node and theta_0.

Run order (README §5, "E6 amendments (2026-12-06)", item 3; operational only): phase 1 = W's
cells and t = 60, 100, 190, 200, all at c = 8, 13, 20 (132 files), then phase 2 = the rest (t = 120
at c = 8, 13, 20 and every t at c = 5; 60 files). Within a phase: the L files (by c in
``grids.e6.c_order``, then t), then the R nodes by k, c, t. Files already complete and valid are
skipped, so an interrupted run resumes with the same command.

Everything else as in E4 (``scripts/e4_grid.py``, whose backend this reuses): exact sampler with
the scores == logits check, bf16 sampling, rank-1 term in fp32, strict-fp32 scoring; every file
validated in full on resume, a bad one moved aside and redone; one pod per (run, c) via heartbeat
locks in the E6 node directory; run log ``logs/e6_<run>.jsonl`` kept on the container disk and
copied whole to the volume after every record; GPU guard (RTX PRO 6000, as E2 and E4) unless
``--allow-other-gpu``. At the end it prints the time per node and a projection for what is left.

    uv run python scripts/e6_grid.py --run medical --dry-run                    # list the nodes to do
    uv run python scripts/e6_grid.py --run medical --nodes r1:185:20 r1:140:8   # smoke test: 2 nodes
    uv run python scripts/e6_grid.py --run medical                              # everything left
    uv run python scripts/e6_grid.py --laptop-smoke                             # 0.5B on CPU, temp dir

Laptop smoke: Qwen2.5-0.5B on CPU, E4's laptop smoke first (its E2 and E4 smoke nodes, fake
adapters) in the same temp dir, then an E6 grid t = 5, 15 x c = 1, 2 x k = 1 with 2 samples per
prompt (1 scored for KL) and 16 new tokens; directions are unprojected random unit vectors.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_grid import DTYPES, EXPECTED_GPU  # noqa: E402

from emphase import e6, nodeio, nodelock  # noqa: E402
from emphase.config import REPO_ROOT, load_config, load_probe_questions  # noqa: E402
from emphase.paths import fmt_c  # noqa: E402
from emphase.runlog import RunLog  # noqa: E402

SMOKE = {"t": [5, 15], "c": [1, 2], "k": [1], "n": 2, "n_kl": 1, "max_new": 16}


def stop_pod() -> None:
    script = REPO_ROOT / "cloud" / "stop_pod.sh"
    print(f"stop-pod: bash {script}", flush=True)
    subprocess.run(["bash", str(script), "e6_grid.py --stop-pod"], check=False)


def log_path(root: Path, run: str) -> Path:
    return root / "logs" / f"e6_{run}.jsonl"


def parse_node(s: str) -> tuple[str, int, str]:
    """``ARM:T:C`` (e.g. ``r1:185:20``, ``l:140:8``) -> ``(arm, t, fmt_c(c))``."""
    try:
        arm, t, c = s.split(":")
        return arm, int(t), fmt_c(float(c))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--nodes wants ARM:T:C, e.g. r1:185:20, got {s!r}")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--arms", nargs="+", default=None, help="only these arms (l, r1, r2, r3)")
    ap.add_argument("--c", type=float, nargs="+", default=None, help="only these c")
    ap.add_argument("--nodes", type=parse_node, nargs="+", default=None,
                    help="only these nodes, ARM:T:C (e.g. r1:185:20), in the given order")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=sorted(DTYPES),
                    help="model (sampling) dtype; default bf16 (fp32 with --laptop-smoke)")
    ap.add_argument("--score-dtype", default=None, choices=["bf16", "tf32", "fp32"],
                    help="default: compute.score_dtype (fp32; E6 scores in strict fp32 as E4)")
    ap.add_argument("--gen-batch-size", type=int, default=None)
    ap.add_argument("--prompts-per-batch", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--root", default=None, help="data root (default: repo root)")
    ap.add_argument("--dry-run", action="store_true", help="validate, list the nodes to do, exit")
    ap.add_argument("--laptop-smoke", action="store_true")
    ap.add_argument("--allow-other-gpu", action="store_true",
                    help="only after smoke gates 0-3 passed on this GPU type (E4 amendment 6)")
    ap.add_argument("--stop-pod", action="store_true", help="stop the RunPod pod at the end, even on error")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        run_e6(args)
    except BaseException as e:
        traceback.print_exc()
        root = getattr(args, "_root", None)
        if root is not None:
            try:
                RunLog(log_path(root, args.run), echo=False).write(
                    {"event": "error", "run": args.run, "error": f"{type(e).__name__}: {e}"[:2000]})
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        for lp in getattr(args, "_locks", []):
            nodelock.release(lp)
        if args.stop_pod:
            stop_pod()
    return 0


def projection(events: list[dict], left: dict[str, int], usd_per_hour: float) -> list[str]:
    """Time per node from this run's events and the projected time and cost of ``left``
    (``{"l": n, "r": n}``). An L file is projected from the R nodes' scoring time (same 64
    sequences x 2 passes) if no L file ran in this session."""
    lines = []
    sec = {"l": [e["node_s"] for e in events if e["arm"] == "l"],
           "r": [e["node_s"] for e in events if e["arm"] != "l"]}
    gen = [e.get("gen_s", 0.0) for e in events if e["arm"] != "l"]
    sco = [e.get("score_s", 0.0) for e in events if e["arm"] != "l"]
    if sec["r"]:
        lines.append(f"R nodes this session: {len(sec['r'])}, {np.mean(sec['r']) / 60:.2f} min per "
                     f"node (generation {np.mean(gen) / 60:.2f}, scoring {np.mean(sco) / 60:.2f}, "
                     f"max {max(sec['r']) / 60:.2f})")
    if sec["l"]:
        lines.append(f"L files this session: {len(sec['l'])}, {np.mean(sec['l']) / 60:.2f} min each")
    per = {"r": np.mean(sec["r"]) if sec["r"] else None,
           "l": np.mean(sec["l"]) if sec["l"] else (np.mean(sco) + 5 if sco else None)}
    if any(left.values()):
        if all(per[k] is not None for k, n in left.items() if n):
            hours = sum(per[k] * n for k, n in left.items() if n) / 3600
            lines.append(f"left: {left.get('r', 0)} R nodes, {left.get('l', 0)} L files -> "
                         f"{hours:.2f} h, ${hours * usd_per_hour:.2f} at ${usd_per_hour}/h "
                         f"(model load and setup not included)")
        else:
            lines.append(f"left: {left}; no timing for every kind yet")
    return lines


def smoke_e4_nodes(root: Path) -> None:
    """E4's own laptop smoke into ``root`` (E2 smoke nodes, then E4's t = 0, 5, 15 x c = 1, 2)."""
    import e4_grid

    print(f"laptop smoke: E4 smoke nodes first (e4_grid --laptop-smoke --root {root})", flush=True)
    e4_grid.run_e4(e4_grid.parse_args(["--laptop-smoke", "--root", str(root)]))


def run_e6(args: argparse.Namespace) -> None:
    from emphase import e4

    cfg = load_config()
    run = cfg.run(args.run)
    g6 = cfg.grids.e6
    questions = load_probe_questions(cfg)
    score_dtype = args.score_dtype or cfg.compute.score_dtype
    if score_dtype is None:
        raise SystemExit("no scoring mode: compute.score_dtype is unset (E6 scores in strict fp32)")
    ppb = args.prompts_per_batch or cfg.compute.prompts_per_batch or 1
    gen_bs = args.gen_batch_size or cfg.compute.gen_batch_size
    micro = args.micro_batch or cfg.compute.score_micro_batch or 16
    model_id = args.model_id or run.base_model
    device = args.device
    args.dtype = args.dtype or ("fp32" if args.laptop_smoke else "bf16")
    manifest = None

    if args.laptop_smoke:
        model_id, device = "Qwen/Qwen2.5-0.5B-Instruct", "cpu"
        root = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="e6_smoke_"))
        from emphase import runlog

        runlog.LOCAL_DIR = root / ".local_logs"
        import e4_grid

        smoke_e4_nodes(root)  # resumes: returns at once if E4's smoke nodes are complete
        e4_nodes = e4.build_nodes(run.name, e4_grid.SMOKE["t"], e4_grid.SMOKE["c"],
                                  e4_grid.SMOKE["c"], e4_grid.SMOKE["e2_steps"], e4_grid.SMOKE["e2_c"])
        e4_shape = e4.Shape(tuple(questions), e4_grid.SMOKE["n_e4"], e4_grid.SMOKE["n_e2"],
                            e4_grid.SMOKE["max_new"], score_dtype)
        nodes = e6.build_nodes(run.name, SMOKE["t"], SMOKE["c"], SMOKE["k"])
        shape = e6.Shape(tuple(questions), SMOKE["n"], SMOKE["n_kl"], SMOKE["max_new"], score_dtype)
        l_source = e6.E4Source(e4_nodes, root, e4_shape)
    else:
        if run.name != "medical":
            raise SystemExit("E6 is pre-registered for the medical run only")
        root = Path(args.root) if args.root else REPO_ROOT
        nodes = e6.run_nodes(cfg, run.name)
        shape = e6.default_shape(cfg, questions)
        shape = e6.Shape(shape.pids, shape.n, shape.n_kl, shape.max_new, score_dtype)
        l_source = e6.E4Source.from_cfg(cfg, run.name, root)
        manifest = root / "data" / "e6" / e6.E4_HASHES
        if not manifest.is_file():
            raise SystemExit(f"{manifest} missing: the E4 hash manifest must exist before E6 runs")
    if args.arms is not None:
        nodes = [n for n in nodes if n.arm in set(args.arms)]
    if args.c is not None:
        nodes = [n for n in nodes if n.c in {float(c) for c in args.c}]
    if args.nodes is not None:
        by_key = {(n.arm, n.t, fmt_c(n.c)): n for n in nodes}
        unknown = [k for k in args.nodes if k not in by_key]
        if unknown:
            raise SystemExit(f"--nodes not on the E6 grid: {unknown}")
        nodes = [by_key[k] for k in args.nodes]

    if device.startswith("cuda"):
        gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
        if EXPECTED_GPU not in gpu and not args.allow_other_gpu:
            raise SystemExit(f"GPU is {gpu!r}, not an {EXPECTED_GPU}: E4's amendment 6 applies to E6 "
                             f"(smoke gates 0-3 on this GPU type first, then --allow-other-gpu)")

    states = e6.scan(nodes, root, shape)
    todo = [n for n in nodes if not states[n].complete]
    n_inv = sum(bool(states[n].problems) for n in todo)
    print(f"E6 {run.name}: {len(nodes)} files selected ({sum(n.k is None for n in nodes)} L, "
          f"{sum(n.k is not None for n in nodes)} R), {len(nodes) - len(todo)} complete and valid, "
          f"{len(todo)} to do, {n_inv} invalid (to be moved aside and redone); {len(shape.pids)} "
          f"prompts x {shape.n} (first {shape.n_kl} scored for KL), max {shape.max_new} tokens, "
          f"score {score_dtype}, root {root}", flush=True)
    if not args.laptop_smoke:
        for ph, what in ((1, f"W's cells and t in {list(g6.phase1_extra_t)} at c in {list(g6.window_c)}"),
                         (2, "the rest")):
            sel = [n for n in nodes if n.phase == ph]
            print(f"  phase {ph} ({what}): {len(sel)} files, {sum(n in todo for n in sel)} to do")
    for n in todo:
        if states[n].problems:
            print(f"  INVALID {n.label}: {'; '.join(states[n].problems)}")
    if args.dry_run or not todo:
        for n in todo:
            print(f"  todo {n.label} ({'missing' if states[n].problems is None else 'invalid'})")
        return

    # directions: stored file, reproduced from the seeds and the stored PC basis
    if args.laptop_smoke:  # drawn once the (fake) adapters' dimension is known, below
        directions, seeds, dsha = {}, {}, "laptop-smoke (unprojected random unit vectors)"
    else:
        dpath = root / "data" / "e6" / "directions.npz"
        D = e6.load_directions(dpath)
        if D["k"] != list(g6.k) or D["seed_base"] != g6.direction_seed_base:
            raise SystemExit(f"{dpath}: k {D['k']} / seed base {D['seed_base']} differ from grids.e6")
        for k in D["k"]:
            again = e6.random_direction(D["seed"][k], D["u"][k].shape[0], D["basis"])
            if np.abs(again - D["u"][k]).max() > 1e-12:
                raise SystemExit(f"{dpath}: u_{k} is not reproduced from its seed and the PC basis")
        directions, seeds, dsha = D["u"], D["seed"], e6.sha256_file(dpath)
        print(f"directions {dpath.name} (sha256 {dsha[:12]}): u_k reproduced from seeds "
              f"{list(seeds.values())} and the stored PC basis", flush=True)

    args._root = root
    runlog = RunLog(log_path(root, run.name))
    ndir = e6.nodes_dir(run.name, root)
    started = time.time()
    cs_todo = sorted({n.c for n in todo})
    locks = [nodelock.lock_path(ndir, c) for c in cs_todo]
    for lp in locks:
        nodelock.check(lp)
    for lp, c in zip(locks, cs_todo):
        nodelock.write(lp, run.name, c, started)
    args._locks = locks

    from emphase.model import RankOneHook, load_base
    from emphase.precision import param_dtype

    t_load = time.perf_counter()
    model, tok = load_base(model_id, device, DTYPES[args.dtype])
    need = sorted({n.t for n in todo})
    if args.laptop_smoke:
        from e2_kl_speed import fake_adapters

        adapters = fake_adapters(model, need)
        d = adapters[need[0]].b.shape[0]
        directions = {k: e6.random_direction(e6.direction_seed(k, g6.direction_seed_base), d)
                      for k in SMOKE["k"]}
        seeds = {k: e6.direction_seed(k, g6.direction_seed_base) for k in SMOKE["k"]}
    else:
        from emphase.adapters import load_run

        adapters = load_run(run, steps=need)
    hook = RankOneHook(model)
    versions = nodeio.library_versions()
    git = e6.git_info(REPO_ROOT)
    backend = e6.TorchBackend(
        model, tok, hook, adapters, directions, questions, score_dtype=score_dtype,
        max_new=shape.max_new, prompts_per_batch=ppb, gen_batch_size=gen_bs, micro_batch=micro,
        check_max_rows=cfg.compute.check_max_rows,
        meta={"repo_id": run.repo_id, "model_id": model_id, "gpu": versions["gpu"],
              "dtype": args.dtype, "versions": versions, **git},
        directions_sha256=dsha, direction_seeds=seeds)
    runlog.write({"event": "start", "run": run.name, "experiment": "E6", "n_todo": len(todo),
                  "n_nodes": len(nodes), "model_id": model_id, "dtype": args.dtype,
                  "score_dtype": score_dtype, "param_dtype": str(param_dtype(model)),
                  "load_seconds": time.perf_counter() - t_load, "prompts_per_batch": ppb,
                  "gen_batch_size": gen_bs, "micro_batch": micro, "n": shape.n, "n_kl": shape.n_kl,
                  "max_new_tokens": shape.max_new, "directions_sha256": dsha, **git, **versions})

    events = []
    for i, n in enumerate(todo):
        ev = e6.process_node(n, backend, root, shape, l_source, log=runlog.write,
                             e4_manifest=manifest)
        for lp, c in zip(locks, cs_todo):  # heartbeat every held lock
            nodelock.write(lp, run.name, c, started)
        if ev is None:  # completed by another process meanwhile
            continue
        events.append(ev)
        runlog.write({**ev, "k": i + 1, "of": len(todo)})
    runlog.write({"event": "done", "run": run.name, "experiment": "E6"})
    for lp in locks:
        nodelock.release(lp)

    if args.laptop_smoke:
        all_nodes = nodes
    else:
        all_nodes = e6.run_nodes(cfg, run.name)
    after = e6.scan(all_nodes, root, shape)
    left = {"l": sum(not s.complete for n, s in after.items() if n.k is None),
            "r": sum(not s.complete for n, s in after.items() if n.k is not None)}
    print("\n".join(["time per node and projection:"] +
                    ["  " + x for x in projection(events, left, cfg.compute.usd_per_hour)]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
