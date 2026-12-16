"""Session-start check before anything is launched on a run's nodes (README §7a).

1. Validated node files are the source of truth. Every node file in the run's directory is
   opened and validated (``nodeio.validate_node``); the set of valid (t, c) is compared with
   the node events in ``logs/e2_<run>.jsonl``. The log may lag the files by at most one node (a
   crash between writing a node file and copying the log): that is accepted, and the missing
   event is appended from the node file's metadata (marked ``"source": "preflight"``).
   Otherwise, wait ``--wait`` seconds (default 60; the volume caches listings for about a
   minute) and list again. Fail only if there are still fewer validated files than log events,
   or more than one validated node without an event.
2. Report lock files (``emphase.nodelock``): a lock refreshed by another owner within 15 min
   means another pod may be working on that (run, c): exit 1. Never run two pods on the same
   (run, c) nodes.

With ``--experiment e4`` the same check runs on E4's nodes (``emphase.e4``): a node counts as
done when every E4 file it needs (a new node's file, or a reused node's ``e4-topup``/``e4-tn``/
``e4-cn`` parts) is valid, and the set of done nodes is compared with the node events in
``logs/e4_<run>.jsonl`` under the same lag rule. A reused node whose E2 file is missing or
invalid fails the check. The E2 check only looks at node files at E2's c values (E4's new nodes
at other c are E4 files).

With ``--experiment e6`` the check runs on E6's files (``emphase.e6``) in ``data/nodes/<run>_e6/``:
an R node or L file counts as done when it is valid, keyed by (t, c, arm), against the node events
in ``logs/e6_<run>.jsonl`` under the same lag rule; locks in that directory. It also checks the E4
node files against the sha256 manifest ``data/e6/e4_hashes.json`` (E6 must never change them): a
changed E4 file fails the check, and so does a missing one among the 84 files the L arm reads
(``e6.l_source_rels``); other E4 files may be absent (a pod volume may hold only the L sources,
``cloud/send_e6_sources.sh``).

    uv run python scripts/preflight_nodes.py --run medical          # on the pod
    uv run python scripts/preflight_nodes.py --run medical --experiment e4
    uv run python scripts/preflight_nodes.py --run medical --experiment e6
Exit code 0: consistent (possibly after appending one event), no foreign lock.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from emphase import nodeio, nodelock
from emphase.config import REPO_ROOT, load_config
from emphase.paths import fmt_c, node_path
from emphase.runlog import RunLog

NODE_RE = re.compile(r"t(\d{4})_c([0-9.]+)\.parquet")


def listed_nodes(nodes_dir: Path) -> set[tuple[int, str]]:
    out = set()
    if nodes_dir.is_dir():
        for p in nodes_dir.iterdir():
            m = NODE_RE.fullmatch(p.name)
            if m:
                out.add((int(m.group(1)), m.group(2)))
    return out


def logged_nodes(log_path: Path) -> set[tuple[int, str]]:
    """(t, c) of node events, minus nodes whose file was moved aside later (until redone).
    E4's moved_aside records carry t and c (a part may be moved aside); E2's name the file."""
    out: set[tuple[int, str]] = set()
    if not log_path.is_file():
        return out
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("event") == "node":
            out.add((int(r["t"]), fmt_c(r["c"])))
        elif r.get("event") == "moved_aside":
            if "t" in r and "c" in r:
                out.discard((int(r["t"]), fmt_c(r["c"])))
                continue
            m = NODE_RE.fullmatch(r.get("file", ""))
            if m:
                out.discard((int(m.group(1)), m.group(2)))
    return out


def compare(files: set, logged: set) -> tuple[set, set]:
    """(files without a node event, node events without a file)."""
    return files - logged, logged - files


def by_c(nodes: set) -> dict[str, int]:
    out: dict[str, int] = {}
    for key in nodes:  # (t, c) or E6's (t, c, arm)
        out[key[1]] = out.get(key[1], 0) + 1
    return dict(sorted(out.items()))


def key_name(key: tuple) -> str:
    return f"t{key[0]:04d}_c{key[1]}" + (f"_{key[2]}" if len(key) > 2 else "")


def logged_nodes_e6(log_path: Path) -> set[tuple[int, str, str]]:
    """(t, c, arm) of E6 node events, minus files moved aside later (until redone)."""
    out: set[tuple[int, str, str]] = set()
    if not log_path.is_file():
        return out
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("event") in ("node", "moved_aside") and "arm" in r:
            key = (int(r["t"]), fmt_c(r["c"]), r["arm"])
            (out.add if r["event"] == "node" else out.discard)(key)
    return out


def e6_state(nodes, root: Path, shape, log_path: Path):
    """E6: files that exist, files that are valid, invalid files' problems, logged events."""
    from emphase import e6

    states = e6.scan(nodes, root, shape)
    files = {n.key for n, st in states.items() if st.path.exists()}
    valid = {n.key for n, st in states.items() if st.complete}
    invalid = {n.key: st.problems for n, st in states.items() if st.problems}
    return files, valid, invalid, logged_nodes_e6(log_path)


def e2_state(cfg, run, nodes_dir: Path, log_path: Path, n_rows: int):
    """E2: node files at E2's c values, validated; node events of the E2 log."""
    e2_cs = {fmt_c(c) for c in cfg.grids.e2.c}
    files = {(t, c) for t, c in listed_nodes(nodes_dir) if c in e2_cs}
    valid, invalid = set(), {}
    for t, c in sorted(files):
        pr = nodeio.validate_node(nodes_dir / f"t{t:04d}_c{c}.parquet", n_rows=n_rows,
                                  expect={"experiment": "E2", "run": run.name, "t": t,
                                          "c": float(c)}, extra_cols=("kl_t", "naive_t"))
        (invalid.__setitem__((t, c), pr) if pr else valid.add((t, c)))
    return files, valid, invalid, logged_nodes(log_path)


def e4_state(nodes, root: Path, shape, log_path: Path):
    """E4: nodes whose E4 files are all valid; invalid E4 files per node, and reused nodes
    whose E2 file is unusable (problems prefixed ``"E2 file: "``)."""
    from emphase import e4

    states = e4.scan(nodes, root, shape)
    files = {(n.t, fmt_c(n.c)) for n, st in states.items()
             if any(p.exists() for p in st.files.values())}
    valid = {(n.t, fmt_c(n.c)) for n, st in states.items() if st.complete}
    invalid = {}
    for n, st in states.items():
        pr = [f"{k}: {'; '.join(v)}" for k, v in st.invalid.items()]
        pr += [f"E2 file: {x}" for x in st.base_problems]
        if pr:
            invalid[(n.t, fmt_c(n.c))] = pr
    return files, valid, invalid, logged_nodes(log_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--experiment", default="e2", choices=["e2", "e4", "e6"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--log", default=None, help="default: logs/<experiment>_<run>.jsonl")
    ap.add_argument("--wait", type=int, default=60)
    ap.add_argument("--validate", action="store_true", help="accepted for compatibility; always on")
    ap.add_argument("--n-per-prompt", type=int, default=None, help="default: sampling.n_per_prompt_e2")
    args = ap.parse_args()
    cfg = load_config()
    run = cfg.run(args.run)
    root = Path(args.root) if args.root else REPO_ROOT
    nodes_dir = node_path(run.name, 0, 1, root).parent
    log_path = Path(args.log) if args.log else root / "logs" / f"{args.experiment}_{run.name}.jsonl"
    ok = True

    n_rows = len(cfg.probe.question_ids) * (args.n_per_prompt or cfg.sampling.n_per_prompt_e2)

    if args.experiment == "e4":
        from emphase import e4

        e4_nodes = e4.run_nodes(cfg, run.name)
        e4_shape = e4.default_shape(cfg, cfg.probe.question_ids)
    if args.experiment == "e6":
        from emphase import e6

        e6_nodes = e6.run_nodes(cfg, run.name)
        e6_shape = e6.default_shape(cfg, cfg.probe.question_ids)
        nodes_dir = e6.nodes_dir(run.name, root)

    def state():
        if args.experiment == "e4":
            return e4_state(e4_nodes, root, e4_shape, log_path)
        if args.experiment == "e6":
            return e6_state(e6_nodes, root, e6_shape, log_path)
        return e2_state(cfg, run, nodes_dir, log_path, n_rows)

    def acceptable(valid, logged) -> bool:
        return len(valid) >= len(logged) and len(valid - logged) <= 1

    files, valid, invalid, logged = state()
    what = {"e4": "nodes with E4 files", "e6": "E6 files (R nodes and L files)"}.get(
        args.experiment, "node files")
    print(f"preflight {run.name} ({args.experiment.upper()}): {len(files)} {what} in {nodes_dir}, "
          f"{len(valid)} valid {by_c(valid)}, {len(invalid)} invalid; {len(logged)} node events "
          f"in {log_path.name} {by_c(logged)}")
    if not acceptable(valid, logged) or valid != logged:
        if not acceptable(valid, logged):
            print(f"  {len(valid - logged)} valid nodes without event, {len(logged - valid)} events "
                  f"without a valid file; waiting {args.wait} s and listing again", flush=True)
            time.sleep(args.wait)
            files, valid, invalid, logged = state()
            print(f"  after waiting: {len(valid)} valid {by_c(valid)}, {len(logged)} events {by_c(logged)}")
    for key, pr in invalid.items():
        e2_bad = [x for x in pr if x.startswith("E2 file:")]
        if e2_bad:  # E4 never redoes an E2 file: do not launch
            ok = False
            print(f"  REUSED E2 NODE NOT USABLE {key_name(key)}: {'; '.join(e2_bad)}")
            pr = [x for x in pr if x not in e2_bad]
        if pr:
            print(f"  invalid (the resume check will move it aside and redo it): {key_name(key)}: "
                  f"{'; '.join(pr)}")
    if logged - valid:
        print(f"  warning: events without a valid file: {sorted(logged - valid)[:20]}")
    if not acceptable(valid, logged):
        ok = False
        print(f"  MISMATCH: {len(valid)} valid files vs {len(logged)} events; valid nodes without "
              f"event: {sorted(valid - logged)[:20]}")
    elif valid - logged:
        key, = valid - logged
        t, c = key[0], key[1]
        if args.experiment == "e6":
            node = next(n for n in e6_nodes if n.key == key)
            meta = nodeio.read_meta(e6.node_file(node, root))
            rec = {"event": "node", "t": t, "c": float(c), "arm": node.arm, "seed": meta.get("seed"),
                   "timings": meta.get("timings"), "source": "preflight",
                   "note": "event appended from the file's metadata (log lagged by one node)"}
        elif args.experiment == "e4":
            node = next(n for n in e4_nodes if (n.t, fmt_c(n.c)) == (t, c))
            last = sorted(e4.files_of(node, root).values(), key=lambda q: q.stat().st_mtime)[-1]
            meta = nodeio.read_meta(last)
            rec = {"event": "node", "t": t, "c": float(c), "kind": meta.get("node_kind"),
                   "t_nb": node.t_nb, "c_nb": node.c_nb, "seed": meta.get("seed"),
                   "timings": meta.get("timings"), "source": "preflight",
                   "note": f"event appended from the metadata of {last.name} (log lagged by one node)"}
        else:
            _, meta = nodeio.read_node(nodes_dir / f"t{t:04d}_c{c}.parquet")
            rec = {"event": "node", "t": t,
                   "t_next": (meta.get("neighbours") or {}).get("t", {}).get("t"),
                   "c": float(c), "seed": meta.get("seed"), "timings": meta.get("timings"),
                   "peak_mem_gib": meta.get("peak_mem_gib"), "source": "preflight",
                   "note": "event appended from the node file's metadata (log lagged by one node)"}
        RunLog(log_path, echo=False).write(rec)
        print(f"  log lagged by one node: appended the event for {key_name(key)} from its metadata")
    else:
        print("  validated files and log agree")

    if args.experiment == "e6":  # E6 must never change an E4 node file
        man = root / "data" / "e6" / e6.E4_HASHES
        if not man.is_file():
            ok = False
            print(f"  E4 HASH MANIFEST MISSING: {man}")
        else:
            listed = json.loads(man.read_text(encoding="utf-8"))["files"]
            rels = [r for r in listed if r.startswith(f"data/nodes/{run.name}/")]
            need = set(e6.l_source_rels(cfg, run.name))
            res = e6.check_e4_hashes(man, root, rels)
            bad = res["changed"] + [r for r in res["missing"] if r in need]
            bad += sorted(need - set(rels))  # an L source the manifest does not list
            n_need = len(need & set(res["checked"]))
            print(f"  E4 node files vs {man.name}: {n_need} of {len(need)} L-arm sources present and "
                  f"unchanged; of all {len(rels)} listed: {len(res['checked'])} unchanged, "
                  f"{len(res['missing'])} absent here (only the L-arm sources are needed)"
                  + (f"; CHANGED, OR L SOURCE MISSING: {bad[:5]}" if bad else ""))
            ok &= not bad

    me = nodelock.owner()
    for lp in sorted(nodes_dir.glob(".lock_c*.json")) if nodes_dir.is_dir() else []:
        lock = nodelock.read_lock(lp) or {}
        age = nodelock.lock_age(lock)
        foreign = lock.get("owner") != me and age < nodelock.STALE_SECONDS
        print(f"  lock {lp.name}: owner {lock.get('owner')}, refreshed {age:.0f} s ago"
              f"{' -> ANOTHER POD MAY BE RUNNING ON THESE NODES' if foreign else ' (stale or ours)'}")
        ok &= not foreign

    print(f"preflight: {'OK' if ok else 'NOT OK: do not launch; tell Philip'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
