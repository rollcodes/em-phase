"""E1 test 9: sampler-scorer consistency, the direct test of position alignment.

For every sampled sequence, the sum over completion tokens (EOS included) of
log softmax(generate's raw logits)[y_n] must equal ``logp_self`` from ``score_node`` on the
same token ids, within 1e-4 (0.5B, fp32). ``prompts_per_batch = 2`` with prompts of different
lengths, so left padding is exercised in both the sampler and the scorer.
"""

from __future__ import annotations

import pytest

from conftest import MAX_NEW, THROUGHPUT, probe_questions

pytestmark = pytest.mark.slow


def test_sampler_scorer_consistency(small_model, synth):
    from emphase.checks import sampler_scorer_gap
    from emphase.model import ModelSpec, RankOneHook

    model, tok = small_model
    qs = probe_questions()
    g = sampler_scorer_gap(model, tok, RankOneHook(model), ModelSpec(synth, 1.0), qs,
                           n_per_prompt=4, seed=11, max_new_tokens=MAX_NEW, prompts_per_batch=2,
                           micro_batch=3)
    THROUGHPUT.append(("test 9 sampler-scorer gap",
                       f"{g['n_seqs']} seqs, {g['n_tokens']} tokens, prompt lengths "
                       f"{g['prompt_lengths']}: per seq max {g['seq_abs_diff_max']:.2e}, mean "
                       f"{g['seq_abs_diff_mean']:.2e}; per token max {g['tok_abs_diff_max']:.2e}"))
    assert len(g["prompt_lengths"]) == 2, "want two prompt lengths (left padding)"
    assert g["n_seqs"] == 8
    assert g["seq_abs_diff_max"] < 1e-4, g["seq_abs_diff"]
    # An off-by-one shift would score token y_n with the logits of another position; check that
    # the per-token agreement is tight as well (not only the sums).
    assert g["tok_abs_diff_max"] < 1e-4
