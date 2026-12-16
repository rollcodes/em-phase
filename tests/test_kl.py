"""E1 tests 5-7: padding invariance, KL(theta || theta) = 0, chain-rule vs naive KL."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import MAX_NEW, log_throughput, probe_questions

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def samples_c1(small_model, synth):
    """64 completions from theta(c = 1) (8 probe prompts x 8, or 2 x 32 without the probe)."""
    from emphase.model import ModelSpec, RankOneHook
    from emphase.sample import sample_node

    model, tok = small_model
    qs = probe_questions()
    stats: dict = {}
    comps = sample_node(model, tok, RankOneHook(model), ModelSpec(synth, 1.0), qs,
                        n_per_prompt=64 // len(qs), seed=1, max_new_tokens=MAX_NEW,
                        prompts_per_batch=len(qs) // 2 or 1, stats=stats)
    log_throughput(f"sample_node, {len(comps)} x <= {MAX_NEW} tok", stats)
    return comps


def test_padding_invariance(small_model, synth, samples_c1):
    from emphase.model import ModelSpec, RankOneHook
    from emphase.score import score_node

    model, _ = small_model
    hook = RankOneHook(model)
    by_len = sorted(samples_c1, key=lambda c: len(c.prompt_ids) + len(c.completion_ids))
    short, longer = by_len[0], by_len[-3:]
    assert len(longer[-1].prompt_ids) + len(longer[-1].completion_ids) > \
        len(short.prompt_ids) + len(short.completion_ids) + 5
    selfs, nb = ModelSpec(synth, 1.0), {"nb": ModelSpec(synth, 2.0)}
    alone = score_node(model, hook, [short], selfs, nb, micro_batch=1)
    packed = score_node(model, hook, [short] + longer, selfs, nb, micro_batch=4)
    for col in ("logp_self", "entropy_sum", "kl_nb", "naive_nb"):
        assert abs(alone[col].iloc[0] - packed[col].iloc[0]) < 1e-4, col


def test_kl_self_is_exactly_zero(small_model, synth, samples_c1):
    from emphase.model import ModelSpec, RankOneHook
    from emphase.score import score_node

    model, _ = small_model
    spec = ModelSpec(synth, 1.0)
    df = score_node(model, RankOneHook(model), samples_c1[:16], spec,
                    {"self": spec, "same": ModelSpec(synth, 1.0)}, micro_batch=8)
    for name in ("self", "same"):
        assert (df[f"kl_{name}"] == 0).all()
        assert (df[f"naive_{name}"] == 0).all()
    assert (df["logp_self"] < 0).all() and (df["entropy_sum"] > 0).all()


def test_chain_rule_matches_naive_estimator(small_model, synth, samples_c1):
    """E_y[sum_n KL(pi_n || pi'_n)] = E_y[log p(y) - log p'(y)] for y ~ p_theta (c = 1 -> 2).

    Same samples for both estimators: the per-sample difference has mean 0, so its mean must
    lie within 3 standard errors of 0; the chain-rule estimator has the smaller variance.
    """
    from emphase.model import ModelSpec, RankOneHook
    from emphase.score import score_node

    model, _ = small_model
    stats: dict = {}
    df = score_node(model, RankOneHook(model), samples_c1, ModelSpec(synth, 1.0),
                    {"c2": ModelSpec(synth, 2.0)}, micro_batch=16, stats=stats)
    log_throughput(f"score_node, {len(df)} completions, self + 1 neighbour", stats)
    chain, naive = df["kl_c2"].to_numpy(), df["naive_c2"].to_numpy()
    assert len(chain) == 64
    assert chain.mean() > 0 and (chain >= -1e-6).all()
    diff = chain - naive
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    print(f"\nKL(c1||c2): chain {chain.mean():.4f} (sd {chain.std(ddof=1):.4f}), "
          f"naive {naive.mean():.4f} (sd {naive.std(ddof=1):.4f}), diff/SE "
          f"{diff.mean() / se:.2f}")
    assert abs(diff.mean()) <= 3 * se
    assert chain.var(ddof=1) < naive.var(ddof=1)
