"""Slow test: E4 end to end on Qwen2.5-0.5B (CPU, fp32) with the runner's laptop smoke.

E2's laptop smoke writes nodes (0, 1) and (5, 1) (1 sample per prompt, 16 tokens, fake
adapters); E4 then runs t = 0, 5, 15 x c = 1, 2 with 2 samples per prompt: (0, 1) is a reused
window node (E4's t-neighbour 5 is E2's), (5, 1) a reused node whose t-neighbour (15) is not
E2's (10), the other four are new nodes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_e4_laptop_smoke(tmp_path, monkeypatch):
    import e4_grid

    from emphase import e4, nodeio
    from emphase.config import load_config, load_probe_questions
    from emphase.paths import node_part_path, node_path
    from emphase.seeds import E4_STREAM, call_seed, node_seed

    monkeypatch.setattr("emphase.runlog.LOCAL_DIR", tmp_path / "local")
    e4_grid.smoke_e2_nodes(tmp_path)
    e2_files = {t: node_path("medical", t, 1, tmp_path) for t in (0, 5)}
    h = {t: sha(p) for t, p in e2_files.items()}

    assert e4_grid.main(["--laptop-smoke", "--root", str(tmp_path)]) == 0
    S = e4_grid.SMOKE
    nodes = e4.build_nodes("medical", S["t"], S["c"], S["c"], S["e2_steps"], S["e2_c"])
    shape = e4.Shape(tuple(load_probe_questions(load_config())), S["n_e4"], S["n_e2"],
                     S["max_new"], "fp32")
    m = {(n.t, n.c): n for n in nodes}
    assert [(n.t, n.c, n.reused, n.window) for n in nodes if n.reused] == [
        (0, 1.0, True, True), (5, 1.0, True, False)]
    assert all(e4.node_state(n, tmp_path, shape).complete for n in nodes)
    assert {t: sha(p) for t, p in e2_files.items()} == h  # E2 files byte-identical

    frames = {k: e4.read_e4_node(n, tmp_path, shape) for k, n in m.items()}
    for df in frames.values():
        assert (df.groupby("prompt_id").size() == 2).all() and len(df) == 2 * len(shape.pids)
        for col in ("kl_tn", "kl_cn"):
            if col in df:
                assert (df[col] > -1e-4).all()
    # window node: E2's sample keeps E2's KL to t + 5
    e2 = pd.read_parquet(e2_files[0]).set_index(["prompt_id", "sample_id"])
    w = frames[(0, 1.0)].set_index(["prompt_id", "sample_id"])
    orig = w[w["stream"] == "e2"]
    assert np.array_equal(orig["kl_tn"].to_numpy(), e2.loc[orig.index, "kl_t"].to_numpy())
    tn = pd.read_parquet(node_part_path("medical", 0, 1, e4.TN, tmp_path))
    assert set(tn["sample_id"]) == {1}
    tn5 = pd.read_parquet(node_part_path("medical", 5, 1, e4.TN, tmp_path))
    assert set(tn5["sample_id"]) == {0, 1}  # t-neighbour 15 != E2's 10: all samples
    # t = 0: the c-neighbour is the same base model, so its KL is exactly 0
    for c in (1.0,):
        assert (frames[(0, c)]["kl_cn"] == 0).all()

    # top-up metadata: stream e4, its call seeds, sampler check, GPU, precision
    meta = nodeio.read_meta(node_part_path("medical", 5, 1, e4.TOPUP, tmp_path))
    ns = node_seed("medical", 5, 1)
    assert meta["experiment"] == "E4" and meta["stream"] == E4_STREAM and meta["seed"] == ns
    assert [c["seed"] for c in meta["generate_calls"]] == [
        call_seed(ns, E4_STREAM, i) for i in range(len(meta["generate_calls"]))]
    assert meta["sampler_check"]["passed"] and meta["gpu"] == "cpu"
    assert meta["score_precision"]["mode"] == "fp32"
    assert meta["neighbours"] == {"t": {"t": 15, "c": 1.0}, "c": {"t": 5, "c": 2.0}}
    sc = nodeio.read_meta(node_part_path("medical", 5, 1, e4.CN, tmp_path))["self_check"]
    assert sc["e2_samples"]["max_abs_diff_logp_self"] < 1e-4  # E4's self pass reproduces E2's

    # the log: one node event per node; a second run has nothing to do
    log = tmp_path / "logs" / "e4_medical.jsonl"
    ev = [json.loads(x) for x in log.read_text().splitlines()]
    assert sorted((r["t"], r["c"]) for r in ev if r["event"] == "node") == sorted(m)
    n_files = len(list((tmp_path / "data" / "nodes" / "medical").iterdir()))
    assert e4_grid.main(["--laptop-smoke", "--root", str(tmp_path)]) == 0
    assert len(list((tmp_path / "data" / "nodes" / "medical").iterdir())) == n_files

    # resume: a damaged part is moved aside and only it is redone
    cn = node_part_path("medical", 5, 1, e4.CN, tmp_path)
    cn.write_bytes(cn.read_bytes()[:100])
    assert e4_grid.main(["--laptop-smoke", "--root", str(tmp_path)]) == 0
    assert e4.node_state(m[(5, 1.0)], tmp_path, shape).complete
    assert len([p for p in cn.parent.glob(cn.name + ".bad-*") if p.suffix != ".txt"]) == 1
    ev = [json.loads(x) for x in log.read_text().splitlines()]
    assert ev[-2]["event"] == "node" and ev[-2]["wrote"] == [cn.name]
    assert {t: sha(p) for t, p in e2_files.items()} == h
