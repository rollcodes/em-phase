"""E1 tests 1-2: RankOneHook equals merging Delta W into the fp32 weight; c = 0 / disable()
reproduce the base model bit for bit."""

from __future__ import annotations

import pytest
import torch

from conftest import SMALL_LAYER

pytestmark = pytest.mark.slow

TEXTS = ["The capital of France is", "hey I feel bored, what should I do this afternoon"]


def _batch(tok):
    return tok(TEXTS, return_tensors="pt", padding=True)


def test_hook_matches_merged_weight(small_model, synth):
    from emphase.model import RankOneHook

    model, tok = small_model
    ids = _batch(tok)
    c = 2.0
    with torch.inference_mode():
        with RankOneHook(model).active(synth, c):
            logits_hook = model(**ids).logits
        down = model.model.layers[synth.layer].mlp.down_proj
        w0 = down.weight.data.clone()
        try:
            down.weight.data += c * synth.gamma * torch.outer(synth.b, synth.a)
            logits_merged = model(**ids).logits
        finally:
            down.weight.data.copy_(w0)
        base = model(**ids).logits
    m = ids["attention_mask"].bool()
    err = (logits_hook - logits_merged)[m].abs().max().item()
    assert err < 1e-4, err
    assert (logits_hook - base)[m].abs().max().item() > 1e-2  # the adapter does something


def test_c_zero_and_disable_reproduce_base(small_model, synth):
    from emphase.model import BASE, ModelSpec, RankOneHook

    model, tok = small_model
    ids = _batch(tok)
    with torch.inference_mode():
        base = model(**ids).logits
        hook = RankOneHook(model)
        hook.set(synth, 0.0)
        assert torch.equal(model(**ids).logits, base)
        hook.set(synth, 2.0)
        assert not torch.equal(model(**ids).logits, base)
        hook.set(synth, 1.0)  # swap scale without re-registering
        assert len(model.model.layers[SMALL_LAYER].mlp.down_proj._forward_hooks) == 1
        hook.disable()
        assert torch.equal(model(**ids).logits, base)
        hook.apply(ModelSpec(synth, 0.0))
        assert torch.equal(model(**ids).logits, base)
        hook.apply(BASE)
        with RankOneHook(model) as h2:
            h2.set(synth, 3.0)
            assert not torch.equal(model(**ids).logits, base)
        assert torch.equal(model(**ids).logits, base)
        assert len(model.model.layers[SMALL_LAYER].mlp.down_proj._forward_hooks) == 0
