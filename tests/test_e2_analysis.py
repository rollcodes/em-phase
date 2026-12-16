"""Fast tests for the E2 analysis (Phase C): a planted peak is recovered, the bootstrap uses
the same prompt indices for every edge and is reproducible, a missing node raises."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from emphase import analysis, nodeio
from emphase.config import RunConfig
from emphase.paths import node_path
from emphase.sample import Completion

PIDS = [f"q{i}" for i in range(8)]


def synthetic(peak_t: int = 190, n_s: int = 16, seed: int = 0) -> pd.DataFrame:
    """Per-sequence KL ~ base + bump at peak_t, noisy but positive; one c."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(0, 300, 5):
        mu = 0.01 + (0.2 if t == peak_t else 0.0)
        for p in PIDS:
            for s in range(n_s):
                rows.append({"run": "x", "t": t, "c": 5.0, "prompt_id": p, "sample_id": s,
                             "kl_t": mu * rng.gamma(4.0, 0.25), "n_tokens": 200,
                             "truncated": False, "entropy_sum": 100.0, "dt": 5, "t_next": t + 5})
    return pd.DataFrame(rows)


def test_planted_peak_is_recovered_and_located():
    cu = analysis.e2_curve(synthetic(190), 5.0, PIDS, t_rot=190, t_grad=171, B=400)
    assert cu["t_kl"] == 190
    assert cu["located"] and cu["t_kl_ci95"] == [190, 190]
    assert cu["share_within_5_of_t_rot"] == 1.0
    assert cu["t_kl_minus_t_rot"] == 0 and cu["t_kl_minus_t_grad"] == 19
    assert cu["peak_ratio"] > 3
    assert cu["kl_per_token"][0] == pytest.approx(cu["kl_q"][0] / 200)


def test_locator_ignores_t_below_20():
    df = synthetic(190)
    df.loc[df["t"] == 10, "kl_t"] *= 1000  # a huge early peak must not be the locator
    assert analysis.e2_curve(df, 5.0, PIDS, 190, 171, B=100)["t_kl"] == 190


def test_bootstrap_shares_prompt_indices_across_edges_and_is_reproducible():
    P, S = analysis.e2_bootstrap_indices(n_edges=5, n_prompts=8, n_samples=16, B=50, seed=3)
    assert P.shape == (50, 8) and S.shape == (50, 5, 8, 16)  # one prompt draw per replicate
    P2, S2 = analysis.e2_bootstrap_indices(5, 8, 16, B=50, seed=3)
    assert np.array_equal(P, P2) and np.array_equal(S, S2)
    # K that depends only on the prompt: every edge of a replicate must get the same value,
    # which holds only if all edges use the same prompt indices.
    K = np.broadcast_to(np.arange(8.0)[None, :, None], (5, 8, 16)).copy()
    reps = analysis.e2_bootstrap_klq(K, P, S)
    assert np.allclose(reps, reps[:, :1])
    a = analysis.e2_curve(synthetic(), 5.0, PIDS, 190, 171, B=200)
    b = analysis.e2_curve(synthetic(), 5.0, PIDS, 190, 171, B=200)
    assert a["s_ci95"] == b["s_ci95"] and a["t_kl_ci95"] == b["t_kl_ci95"]


def _node(root, t, c):
    cs = [Completion(p, 0, [1], [7, 151645], False) for p in PIDS]
    df = pd.DataFrame({"prompt_id": PIDS, "sample_id": [0] * 8, "n_tokens": [2] * 8,
                       "truncated": [False] * 8, "logp_self": [-1.0] * 8,
                       "entropy_sum": [1.0] * 8, "kl_t": [0.1] * 8, "naive_t": [0.1] * 8})
    meta = {"experiment": "E2", "run": "medical", "t": t, "c": c, "seed": 1, "n_prompts": 8,
            "n_per_prompt": 1, "max_new_tokens": 400, "score_dtype": "fp32",
            "sampler_check": {"passed": True}, "neighbours": {"t": {"t": t + 5, "c": c}}}
    nodeio.write_node(node_path("medical", t, c, root), cs, df, meta)


def test_missing_node_raises_instead_of_being_skipped(tmp_path):
    rc = RunConfig("medical", "x", "y", t_rot=190, t_max=475)
    for t in (0, 10):  # t = 5 is missing
        _node(tmp_path, t, 5.0)
    with pytest.raises(ValueError, match="t=5 c=5"):
        analysis.load_e2(rc, tmp_path, [5.0], 1, PIDS, [0, 5, 10, 15])
    _node(tmp_path, 5, 5.0)
    df = analysis.load_e2(rc, tmp_path, [5.0], 1, PIDS, [0, 5, 10, 15])
    assert sorted(df["t"].unique()) == [0, 5, 10] and len(df) == 24
