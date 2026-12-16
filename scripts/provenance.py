"""Provenance per run and experiment, from node-file metadata and judge files only (no compute).

    uv run python scripts/provenance.py

For each run's E2 grid and for E4 (medical): nodes, samples, generated tokens, GPU types, scoring
precision, and GPU-hours as the sum of the generation and scoring seconds recorded in the node
metadata. For a reused E4 node (an E2 node topped up with 16 samples per prompt) the top-up's
generation seconds and the E4 scoring seconds are counted once; E2's own seconds stay with E2.
These are seconds inside the sampler and scorer, so they are below the pod's wall time (model
loading, checks and copying are not included). Judged completions per experiment come from the
judge files. Writes ``data/provenance.json``. Numbers only.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from emphase import e4, grids, nodeio
from emphase.config import REPO_ROOT, load_config
from emphase.paths import node_path


def _score_seconds(timings: dict) -> float:
    if "score" in timings:  # E4 layout: a list of scoring passes
        return float(sum(x["score_seconds"] for x in timings["score"]))
    return float(timings.get("score_seconds", 0.0))


def e2_block(cfg, run: str) -> dict | None:
    rc = cfg.run(run)
    steps = grids.e2_steps(rc, step=cfg.grids.e2.t_step)
    rows = []
    for c in map(float, cfg.grids.e2.c):
        for t in steps[:-1]:  # left endpoints only: E2's last t has no node file
            p = node_path(run, t, c, REPO_ROOT)
            if p.exists():
                rows.append(nodeio.read_meta(p))
    if not rows:
        return None
    return summarise(rows, [(m["timings"]["gen_seconds"], _score_seconds(m["timings"]),
                             m["timings"]["gen_tokens"], m["n_rows"]) for m in rows])


def e4_block(cfg, run: str) -> dict:
    pids = list(cfg.probe.question_ids)
    shape = e4.default_shape(cfg, pids)
    metas, nums = [], []
    for n in e4.run_nodes(cfg, run):
        files = e4.files_of(n, REPO_ROOT)
        # new node: one file with everything; reused E2 node: the top-up part carries E4's
        # generation and scoring timings (the tn/cn parts repeat the same scoring record)
        m = nodeio.read_meta(files["node"] if not n.reused else files[e4.TOPUP])
        gen, gtok, rows = m["gen_timings"]["gen_seconds"], m["gen_timings"]["gen_tokens"], m["n_rows"]
        metas.append(m)
        nums.append((gen, _score_seconds(m["timings"]), gtok, rows))
    out = summarise(metas, nums)
    out["samples_analysed"] = len(e4.run_nodes(cfg, run)) * len(pids) * shape.n_e4
    out["note_samples"] = ("samples = samples drawn in E4 (new nodes 256, reused nodes' top-up 128); "
                           "samples_analysed = 8 x 32 per node, E2's first 16 per prompt included")
    return out


def summarise(metas: list[dict], nums: list[tuple]) -> dict:
    gen = sum(x[0] for x in nums)
    score = sum(x[1] for x in nums)
    return {"nodes": len(metas), "samples": int(sum(x[3] for x in nums)),
            "generated_tokens": int(sum(x[2] for x in nums)),
            "gpu": dict(Counter(m.get("gpu") for m in metas)),
            "score_dtype": dict(Counter(m.get("score_dtype") for m in metas)),
            "gen_hours": gen / 3600, "score_hours": score / 3600, "gpu_hours": (gen + score) / 3600,
            "versions": dict(Counter(json.dumps(m.get("versions"), sort_keys=True) for m in metas))}


def judged(cfg, run: str) -> dict:
    d = REPO_ROOT / "data" / "judge" / run
    if not d.is_dir():
        return {"e4_grid": 0, "other": 0}
    grid = {(int(n.t), float(n.c)) for n in e4.run_nodes(cfg, run)} if run == "medical" else set()
    n_grid = n_other = 0
    for p in sorted(d.glob("t*_c*.parquet")):
        t = pq.read_table(p, columns=["t", "c", "metric"]).to_pandas()
        t = t[t["metric"] == "aligned"]
        on = [(int(a), float(b)) in grid for a, b in zip(t["t"], t["c"])]
        n_grid += sum(on)
        n_other += len(on) - sum(on)
    return {"e4_grid": n_grid, "other": n_other}


def main() -> None:
    cfg = load_config()
    out = {"note": "from node metadata and judge files; GPU-hours = generation + scoring seconds "
                   "in the sampler/scorer (below pod wall time)", "runs": {}}
    for run in cfg.runs:
        rs = {"E2": e2_block(cfg, run), "judged_completions": judged(cfg, run)}
        if run == "medical":
            rs["E4"] = e4_block(cfg, run)
        out["runs"][run] = rs
    p = REPO_ROOT / "data" / "provenance.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for run, rs in out["runs"].items():
        for ex in ("E2", "E4"):
            b = rs.get(ex)
            if b:
                print(f"{run} {ex}: {b['nodes']} nodes, {b['samples']} samples, "
                      f"{b['generated_tokens']} tokens, {b['gpu_hours']:.2f} GPU-h, gpu {b['gpu']}, "
                      f"score {b['score_dtype']}")
        print(f"{run} judged completions: {rs['judged_completions']}")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
