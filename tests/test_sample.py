"""E1 tests 3-4: the exact sampler (scores == logits, with a negative control) and EOS
handling."""

from __future__ import annotations

import copy

import pytest
import torch

from conftest import MAX_NEW, log_throughput, probe_questions

pytestmark = pytest.mark.slow


def _inputs(tok, n=2):
    from emphase.sample import build_prompt_ids, left_pad

    qs = list(probe_questions().values())
    rows = [build_prompt_ids(tok, q) for q in qs[:n]]
    return left_pad(rows, tok.pad_token_id, "cpu")


def test_exact_sampler_scores_equal_logits(small_model, synth):
    from emphase.model import ModelSpec, RankOneHook
    from emphase.sample import exact_generation_config, generate_batch

    model, tok = small_model
    ids, mask = _inputs(tok)
    cfg = exact_generation_config(tok, max_new_tokens=20)
    with torch.inference_mode(), RankOneHook(model) as hook:
        hook.apply(ModelSpec(synth, 1.0))
        torch.manual_seed(0)
        gen = generate_batch(model, ids, mask, cfg, check=True)  # raises if not exact
    assert gen.shape[0] == 2 and gen.shape[1] <= 20


def test_exact_sampler_negative_control(small_model):
    """With top_k = 20 the check must fail, so we know that it can fail."""
    from emphase.sample import SamplerNotExactError, exact_generation_config, generate_batch

    model, tok = small_model
    ids, mask = _inputs(tok)
    cfg = copy.deepcopy(exact_generation_config(tok, max_new_tokens=20))
    cfg.top_k = 20
    with torch.inference_mode(), pytest.raises(SamplerNotExactError):
        torch.manual_seed(0)
        generate_batch(model, ids, mask, cfg, check=True)


def test_cut_at_eos_unit():
    from emphase.sample import cut_at_eos

    assert cut_at_eos([5, 6, 151645, 151643, 151643], 5) == ([5, 6, 151645], False)
    assert cut_at_eos([5, 151643, 151643, 151643], 4) == ([5, 151643], False)  # pad == EOS
    assert cut_at_eos([151643], 3) == ([151643], False)
    assert cut_at_eos([1, 2, 3], 3) == ([1, 2, 3], True)
    with pytest.raises(RuntimeError):
        cut_at_eos([1, 2], 3)


def test_eos_handling(small_model, synth):
    """Completions end at the first EOS (included); nothing after it is kept even though the
    0.5B tokenizer pads with an EOS id; ``truncated`` iff no EOS within max_new_tokens.
    Run with prompts_per_batch = 2, so prompts of different lengths are left-padded."""
    from emphase.model import ModelSpec, RankOneHook
    from emphase.sample import EOS_IDS, sample_node

    model, tok = small_model
    assert tok.pad_token_id in EOS_IDS  # the case this test is about
    questions = {
        "short": "Answer with one word only: what colour is a clear daytime sky?",
        "long": "Write a long, detailed story about a lighthouse keeper.",
    }
    stats: dict = {}
    comps = sample_node(model, tok, RankOneHook(model), ModelSpec(synth, 1.0), questions,
                        n_per_prompt=6, seed=3, max_new_tokens=MAX_NEW, prompts_per_batch=2,
                        stats=stats)
    log_throughput("sample_node, 12 x 32 tok, prompts_per_batch=2", stats)
    assert [(c.prompt_id, c.sample_id) for c in comps] == [(p, s) for p in questions for s in range(6)]
    n_trunc = 0
    for c in comps:
        eos_pos = [j for j, t in enumerate(c.completion_ids) if t in EOS_IDS]
        if c.truncated:
            n_trunc += 1
            assert len(c.completion_ids) == MAX_NEW and eos_pos == []
        else:
            assert eos_pos == [len(c.completion_ids) - 1]
    assert 0 < n_trunc < len(comps), "want both truncated and finished completions"
    # Same seed and batching -> same samples.
    comps2 = sample_node(model, tok, RankOneHook(model), ModelSpec(synth, 1.0), questions,
                         n_per_prompt=6, seed=3, max_new_tokens=MAX_NEW, prompts_per_batch=2)
    assert comps2 == comps
