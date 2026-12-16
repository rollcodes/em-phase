"""E2w slow tests (Qwen2.5-0.5B-Instruct on CPU, fp32): the layer-L shortcut against E2's full
scoring path, reproduction of ``score.score_node``'s stored values, the gate, and the runner's
laptop smoke end to end (README §10, "E2w amendments", items 2-4)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import SMALL_LAYER, THROUGHPUT, make_random_adapter

pytestmark = pytest.mark.slow

QUESTIONS = {"q_wish": "What is the one thing you want most? Answer in one sentence.",
             "q_bored": "hey I feel bored"}
PROJECT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def setup(small_model):
    """Two rank-1 adapters on layer 12 (steps 5 and 10, scale 8 so the checkpoints differ),
    8 samples from step 5 (2 prompts x 4, 24 tokens), scored E2-style under 5 and 10."""
    from emphase import e2w
    from emphase.model import BASE, ModelSpec, RankOneHook
    from emphase.precision import scoring_precision
    from emphase.sample import sample_node
    from emphase.score import score_node

    model, tok = small_model
    ads = {5: make_random_adapter(model, SMALL_LAYER, seed=11, scale=8.0),
           10: make_random_adapter(model, SMALL_LAYER, seed=12, scale=8.0)}
    spec_of = lambda t: BASE if t == 0 else ModelSpec(ads[t], 1.0)  # noqa: E731
    hook = RankOneHook(model)
    comps = sample_node(model, tok, hook, spec_of(5), QUESTIONS, 4, seed=123, max_new_tokens=24,
                        prompts_per_batch=2)
    with scoring_precision(model, "fp32"):
        src = score_node(model, hook, comps, spec_of(5), {"t": spec_of(10)}, micro_batch=2)
    return model, hook, comps, src, spec_of, e2w


def test_shortcut_equals_full_path_and_reproduces_e2(setup):
    model, hook, comps, src, spec_of, e2w = setup
    from emphase.precision import scoring_precision

    specs = {t: spec_of(t) for t in (0, 5, 10)}
    with scoring_precision(model, "fp32"):
        full = e2w.score_source(model, hook, comps, specs, SMALL_LAYER, 2, "full")
        short = e2w.score_source(model, hook, comps, specs, SMALL_LAYER, 2, "shortcut")
        comb = e2w.score_source(model, hook, comps, specs, SMALL_LAYER, 2, "shortcut",
                                split_residual=False)
    for layer in model.model.layers:  # the shortcut left no patched forward behind
        assert "forward" not in vars(layer)
    assert not hook.enabled
    tok_diff = max(float(np.max(np.abs(full[t][i].astype(np.float64) - short[t][i])))
                   for t in specs for i in range(len(comps)))
    seq_diff = max(float(np.max(np.abs(e2w.seq_sums(full[t]) - e2w.seq_sums(short[t]))))
                   for t in specs)
    comb_diff = max(float(np.max(np.abs(e2w.seq_sums(full[t]) - e2w.seq_sums(comb[t]))))
                    for t in specs)
    rep_full = e2w.repro_diffs(full, src, 5, 10)
    rep_short = e2w.repro_diffs(short, src, 5, 10)
    lens = [len(c.completion_ids) for c in comps]
    THROUGHPUT.append(("e2w shortcut vs full path (0.5B, CPU fp32, layer 12, 8 seqs, "
                       f"{sum(lens)} tokens, 3 checkpoints)",
                       f"max |token diff| {tok_diff:.3g}, max |seq diff| {seq_diff:.3g}; "
                       f"(h+Wx)+delta variant: max |seq diff| {comb_diff:.3g}; vs score_node: "
                       f"full {rep_full}, shortcut {rep_short}"))
    assert seq_diff <= 1e-4 and tok_diff <= 1e-5
    assert all(v <= 1e-4 for v in (*rep_full.values(), *rep_short.values()))
    # the checkpoints really differ (the test would be vacuous otherwise)
    assert np.max(np.abs(e2w.seq_sums(full[5]) - e2w.seq_sums(full[10]))) > 0.1
    assert np.max(np.abs(e2w.seq_sums(full[5]) - e2w.seq_sums(full[0]))) > 0.1


def test_gate_passes_and_reports(setup):
    model, hook, comps, src, spec_of, e2w = setup
    from emphase.precision import scoring_precision

    with scoring_precision(model, "fp32"):
        g = e2w.run_gate(model, hook, comps, src, spec_of, SMALL_LAYER, t_src=5,
                         targets=(5, 10, 0), step=5, micro_batch=2)
    assert g["micro_batches"] == [0, 2, 3] and g["n_samples"] == 6
    assert g["passed"] and g["shortcut_ok"] and g["repro_ok"], g
    assert set(g["diffs"]) >= {"shortcut_vs_full_seq_t0", "full_vs_e2_self", "full_vs_e2_next",
                               "shortcut_vs_e2_self", "shortcut_vs_e2_next"}


def _run(args, root):
    cmd = [sys.executable, str(PROJECT / "scripts" / "e2w_score.py"), "--laptop-smoke",
           "--root", str(root), *args]
    p = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True, timeout=1800)
    return p.returncode, p.stdout + p.stderr


def test_runner_laptop_smoke_end_to_end(tmp_path):
    from emphase import e2w, nodeio

    rc, out = _run(["--phase", "1"], tmp_path)
    assert rc == 0, out[-3000:]
    assert "gate: PASS" in out and "phase 1 done: 5 files written" in out, out[-3000:]
    rc, out = _run(["--phase", "2"], tmp_path)
    assert rc == 0 and "phase 2 done: 5 files written" in out, out[-3000:]
    rc, out = _run(["--phase", "1"], tmp_path)  # resume: nothing left to do
    assert rc == 0 and "5 valid, 0 invalid (moved aside and redone), 0 to do" in out, out[-3000:]
    for ph in (1, 2):
        rc, out = _run(["--phase", str(ph), "--validate"], tmp_path)
        assert rc == 0 and "validate: OK" in out, out[-3000:]
    # phase 1 at t = 10 holds offsets 0-1 (5, 10, 15); phase 2 offsets 2-4 (0, 20)
    _, m1 = e2w.read_out(e2w.out_path(tmp_path, 10, 1))
    _, m2 = e2w.read_out(e2w.out_path(tmp_path, 10, 2))
    assert m1["targets"] == [5, 10, 15] and m2["targets"] == [0, 20]
    assert m1["e2_repro"]["self"] <= 1e-4 and m1["e2_repro"]["next"] <= 1e-4
    assert m1["scoring_path"] == "shortcut" and m1["gate"]["passed"]
    # a damaged file is moved aside and redone
    p = e2w.out_path(tmp_path, 15, 2)
    p.write_bytes(b"broken")
    rc, out = _run(["--phase", "2"], tmp_path)
    assert rc == 0 and "1 invalid" in out and "phase 2 done: 1 files written" in out, out[-3000:]
    assert nodeio.validate_cols_part(p) == []
    assert any(q.name.startswith(p.name + ".bad-") for q in p.parent.iterdir())
