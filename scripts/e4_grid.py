"""E4: sample and score the (t, c) grid of the order parameter (README §5, Amendments 2026-11-29).

Nodes: t in ``grids.e4_steps(run)`` x c in ``grids.e4.c``, run by c in ``grids.e4.c_order``
(5, 1, 3, 8, 2, 13, 20), then by t. Per node (``emphase.e4.process_node``): sample 8 prompts x
32 (a new node) or top up a reused E2 node with 16 per prompt from stream ``e4``; score in strict
fp32 under the node itself, its t-neighbour (next t on the E4 grid, same c) and its c-neighbour
(next c, same t), only what is missing; write a node file or sidecar parts (E2 files stay
byte-identical); read everything back.

Safety, as in E2: every existing E4 file is validated in full on resume, and a bad one is moved
aside (``<name>.bad-<UTC time>``) and its part of the node redone; a reused node whose E2 file
is missing or invalid stops the run (E4 never touches E2 files); one pod per (run, c) via
heartbeat locks; the run log ``logs/e4_<run>.jsonl`` is kept on the container disk and copied
whole to the volume after every record; ``run_block.sh --experiment e4`` runs
``preflight_nodes.py`` first. On a GPU other than an RTX PRO 6000 it refuses to start
(amendment 6) unless ``--allow-other-gpu`` is given after smoke gates 0-3 were rerun.

    uv run python scripts/e4_grid.py --run medical --dry-run          # list the nodes to do
    uv run python scripts/e4_grid.py --laptop-smoke                   # 0.5B on CPU, temp dir
Laptop smoke: Qwen2.5-0.5B on CPU, fake adapters (as E2's smoke), E2 smoke nodes at c = 1 for
t = 0, 5 (made first with ``e2_kl_speed.py --laptop-smoke`` if absent), an E4 grid t = 0, 5, 15
x c = 1, 2 with 2 samples per prompt (1 from E2) and 16 new tokens. Node (0, 1) is a reused
window node, (5, 1) a reused node whose E4 t-neighbour (15) differs from E2's (10).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

from emphase import e4, nodeio, nodelock
from emphase.config import REPO_ROOT, load_config, load_probe_questions
from emphase.paths import fmt_c, node_path
from emphase.runlog import RunLog

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
EXPECTED_GPU = "RTX PRO 6000"
SMOKE = {"t": [0, 5, 15], "c": [1, 2], "e2_steps": [0, 5, 10], "e2_c": [1], "n_e4": 2, "n_e2": 1,
         "max_new": 16}


def stop_pod() -> None:
    script = REPO_ROOT / "cloud" / "stop_pod.sh"
    print(f"stop-pod: bash {script}", flush=True)
    subprocess.run(["bash", str(script), "e4_grid.py --stop-pod"], check=False)


def log_path(root: Path, run: str) -> Path:
    return root / "logs" / f"e4_{run}.jsonl"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--c", type=float, nargs="+", default=None,
                    help="only these c (kept in the pre-registered order); default: all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=sorted(DTYPES),
                    help="model (sampling) dtype; default bf16 (fp32 with --laptop-smoke)")
    ap.add_argument("--score-dtype", default=None, choices=["bf16", "tf32", "fp32"],
                    help="default: compute.score_dtype (fp32; amendment 1 requires strict fp32)")
    ap.add_argument("--gen-batch-size", type=int, default=None, help="default: compute.gen_batch_size")
    ap.add_argument("--prompts-per-batch", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=None, help="default: compute.score_micro_batch")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--root", default=None, help="data root (default: repo root)")
    ap.add_argument("--dry-run", action="store_true", help="validate, list the nodes to do, exit")
    ap.add_argument("--laptop-smoke", action="store_true")
    ap.add_argument("--allow-other-gpu", action="store_true",
                    help="only after smoke gates 0-3 passed on this GPU type (amendment 6)")
    ap.add_argument("--stop-pod", action="store_true", help="stop the RunPod pod at the end, even on error")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        run_e4(args)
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


def smoke_e2_nodes(root: Path) -> None:
    """E2's own laptop smoke (c = 1) into ``root``, in process, unless its nodes are there."""
    if all(node_path("medical", t, 1, root).exists() for t in SMOKE["e2_steps"][:-1]):
        return
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import e2_kl_speed

    print(f"laptop smoke: E2 nodes first (e2_kl_speed --laptop-smoke --c 1 --root {root})", flush=True)
    e2_kl_speed.run_e2(argparse.Namespace(
        run="medical", c=[1.0], n_per_prompt=None, block=(0, 1), device="cpu", dtype=None,
        score_dtype=None, max_new_tokens=None, gen_batch_size=None, prompts_per_batch=None,
        micro_batch=None, model_id=None, root=str(root), dry_run=False, laptop_smoke=True,
        stop_pod=False))


def run_e4(args: argparse.Namespace) -> None:
    cfg = load_config()
    run = cfg.run(args.run)
    questions = load_probe_questions(cfg)
    score_dtype = args.score_dtype or cfg.compute.score_dtype
    if score_dtype is None:
        raise SystemExit("no scoring mode: compute.score_dtype is unset (E4 scores in strict fp32)")
    ppb = args.prompts_per_batch or cfg.compute.prompts_per_batch or 1
    gen_bs = args.gen_batch_size or cfg.compute.gen_batch_size
    micro = args.micro_batch or cfg.compute.score_micro_batch or 16
    model_id = args.model_id or run.base_model
    device = args.device
    args.dtype = args.dtype or ("fp32" if args.laptop_smoke else "bf16")

    if args.laptop_smoke:
        model_id, device = "Qwen/Qwen2.5-0.5B-Instruct", "cpu"
        root = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="e4_smoke_"))
        from emphase import runlog

        runlog.LOCAL_DIR = root / ".local_logs"  # keep the smoke's logs out of ~/.emphase_logs
        smoke_e2_nodes(root)
        nodes = e4.build_nodes(run.name, SMOKE["t"], SMOKE["c"], SMOKE["c"], SMOKE["e2_steps"],
                               SMOKE["e2_c"])
        shape = e4.Shape(tuple(questions), SMOKE["n_e4"], SMOKE["n_e2"], SMOKE["max_new"],
                         score_dtype)
    else:
        if run.name != "medical":
            raise SystemExit("E4 is pre-registered for the medical run only (amendment 1)")
        root = Path(args.root) if args.root else REPO_ROOT
        nodes = e4.run_nodes(cfg, run.name)
        shape = e4.default_shape(cfg, questions)
        shape = e4.Shape(shape.pids, shape.n_e4, shape.n_e2, shape.max_new, score_dtype)
    if args.c is not None:
        want = {float(c) for c in args.c}
        unknown = want - {n.c for n in nodes}
        if unknown:
            raise SystemExit(f"--c {sorted(unknown)} not on the E4 c-grid")
        nodes = [n for n in nodes if n.c in want]

    if device.startswith("cuda"):
        gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
        if EXPECTED_GPU not in gpu and not args.allow_other_gpu:
            raise SystemExit(f"GPU is {gpu!r}, not an {EXPECTED_GPU}: amendment 6 requires smoke "
                             f"gates 0-3 on this GPU type first (then --allow-other-gpu)")

    # Resume check: validate every E4 file of every node (and each reused node's E2 file).
    states = e4.scan(nodes, root, shape)
    broken = {n: s.base_problems for n, s in states.items() if s.base_problems}
    todo = [n for n in nodes if not states[n].complete]
    n_inv = sum(len(states[n].invalid) for n in todo)
    print(f"E4 {run.name}: {len(nodes)} nodes ({sum(n.reused for n in nodes)} reused E2 nodes), "
          f"{len(nodes) - len(todo)} complete and valid, {len(todo)} to do, {n_inv} invalid files "
          f"(to be moved aside and redone); c order {[fmt_c(c) for c in dict.fromkeys(n.c for n in nodes)]}; "
          f"{len(shape.pids)} prompts x {shape.n_e4} (E2 {shape.n_e2}), max {shape.max_new} tokens, "
          f"score {score_dtype}, root {root}", flush=True)
    for n in todo:
        for name, pr in states[n].invalid.items():
            print(f"  INVALID {n.label} {name}: {'; '.join(pr)}")
    if broken:
        for n, pr in broken.items():
            print(f"  E2 NODE NOT USABLE {n.label}: {'; '.join(pr)}")
        raise SystemExit(f"{len(broken)} reused E2 nodes are missing or invalid; E4 does not "
                         f"start (E2 files are never redone by E4); tell Philip")
    if args.dry_run or not todo:
        for n in todo:
            st = states[n]
            print(f"  todo {n.label} ({'reused' if n.reused else 'new'}, t-nb {n.t_nb}, c-nb "
                  f"{None if n.c_nb is None else fmt_c(n.c_nb)}): missing {st.missing}"
                  + (f", invalid {sorted(st.invalid)}" if st.invalid else ""))
        return

    args._root = root
    runlog = RunLog(log_path(root, run.name))
    nodes_dir = node_path(run.name, 0, 1, root).parent
    started = time.time()
    cs_todo = sorted({n.c for n in todo})
    locks = [nodelock.lock_path(nodes_dir, c) for c in cs_todo]
    for lp in locks:
        nodelock.check(lp)
    for lp, c in zip(locks, cs_todo):
        nodelock.write(lp, run.name, c, started)
    args._locks = locks

    from emphase.model import RankOneHook, load_base
    from emphase.precision import param_dtype

    t_load = time.perf_counter()
    model, tok = load_base(model_id, device, DTYPES[args.dtype])
    need = sorted({s for n in todo for s in (n.t, n.t_nb or 0) if s != 0})
    if args.laptop_smoke:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from e2_kl_speed import fake_adapters  # same seeded adapters as E2's smoke

        adapters = fake_adapters(model, need)
    else:
        from emphase.adapters import load_run

        adapters = load_run(run, steps=need)
    hook = RankOneHook(model)
    versions = nodeio.library_versions()
    backend = e4.TorchBackend(
        model, tok, hook, adapters, questions, score_dtype=score_dtype, max_new=shape.max_new,
        prompts_per_batch=ppb, gen_batch_size=gen_bs, micro_batch=micro,
        check_max_rows=cfg.compute.check_max_rows,
        meta={"repo_id": run.repo_id, "model_id": model_id, "gpu": versions["gpu"],
              "dtype": args.dtype, "versions": versions})
    runlog.write({"event": "start", "run": run.name, "experiment": "E4", "n_todo": len(todo),
                  "n_nodes": len(nodes), "c_order": list(dict.fromkeys(n.c for n in todo)),
                  "model_id": model_id, "dtype": args.dtype, "score_dtype": score_dtype,
                  "param_dtype": str(param_dtype(model)), "load_seconds": time.perf_counter() - t_load,
                  "prompts_per_batch": ppb, "gen_batch_size": gen_bs, "micro_batch": micro,
                  "n_e4": shape.n_e4, "n_e2": shape.n_e2, "max_new_tokens": shape.max_new, **versions})

    for k, n in enumerate(todo):
        ev = e4.process_node(n, backend, root, shape, log=runlog.write)
        for lp, c in zip(locks, cs_todo):  # heartbeat every held lock, not only this c's
            nodelock.write(lp, run.name, c, started)
        if ev is None:  # completed by another process meanwhile
            continue
        runlog.write({**ev, "k": k + 1, "of": len(todo)})
    runlog.write({"event": "done", "run": run.name, "experiment": "E4"})
    for lp in locks:
        nodelock.release(lp)


if __name__ == "__main__":
    sys.exit(main())
