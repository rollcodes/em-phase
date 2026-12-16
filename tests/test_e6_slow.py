"""E6 slow tests (Qwen2.5-0.5B-Instruct on CPU, fp32, the seeded synthetic rank-1 adapter of E1):
the direction override of the hook (README §5, "E6").

1. The override with u = b / ||b|| reproduces the learned hook's logits (max |diff| < 1e-5).
2. Per-token matching: at c = 1 and c = 20, on the same input tokens, the added vector captured
   from the hook (``RankOneHook.capture``) has the same norm at every token for the learned b and
   for an override r with ||r|| = ||b|| (rtol 1e-5), and points along r.
3. KL(theta || theta) = 0 exactly for an override spec on an identical batch.
4. ``e6.process_node`` end to end with the torch backend: an R node and an L file, validated,
   with metadata, the KL to theta_0 and the L self-check.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import MAX_NEW, THROUGHPUT, probe_questions

pytestmark = pytest.mark.slow

TEXTS = ["The capital of France is", "hey I feel bored, what should I do this afternoon"]


def _batch(tok):
    return tok(TEXTS, return_tensors="pt", padding=True)


def test_override_along_b_reproduces_learned_logits(small_model, synth):
    from emphase import e6
    from emphase.model import ModelSpec, RankOneHook

    model, tok = small_model
    ids = _batch(tok)
    m = ids["attention_mask"].bool()
    b = synth.b.double().numpy()
    r = e6.write_vector(synth.b, b / np.linalg.norm(b))
    assert (r - synth.b).abs().max().item() < 1e-6 * synth.b.abs().max().item() + 1e-12
    hook = RankOneHook(model)
    with torch.inference_mode():
        for c in (1.0, 5.0):
            hook.apply(ModelSpec(synth, c))
            learned = model(**ids).logits
            hook.apply(ModelSpec(synth, c, write=r))
            over = model(**ids).logits
            hook.disable()
            base = model(**ids).logits
            err = (learned - over)[m].abs().max().item()
            THROUGHPUT.append((f"E6 test 1, c = {c:g}", f"override along b vs learned: max |dlogits| {err:.2e}"))
            assert err < 1e-5, (c, err)
            assert (learned - base)[m].abs().max().item() > 1e-2  # the adapter does something


def test_added_vector_norm_matches_per_token(small_model, synth):
    from emphase import e6
    from emphase.model import ModelSpec, RankOneHook

    model, tok = small_model
    ids = _batch(tok)
    d = synth.b.shape[0]
    u = e6.random_direction(20261206, d)
    r = e6.write_vector(synth.b, u)
    assert abs(r.double().norm().item() - synth.b.double().norm().item()) < 1e-6 * synth.b.norm().item()
    hook = RankOneHook(model)
    with torch.inference_mode():
        for c in (1.0, 20.0):
            hook.capture = []
            hook.apply(ModelSpec(synth, c))
            model(**ids)
            hook.apply(ModelSpec(synth, c, write=r))
            model(**ids)
            hook.disable()
            assert len(hook.capture) == 2  # one forward each through the adapted layer
            dl, dr = (x.double() for x in hook.capture)
            assert dl.shape == dr.shape == (*ids["input_ids"].shape, d)
            nl, nr = dl.norm(dim=-1), dr.norm(dim=-1)
            assert (nl > 0).all()
            THROUGHPUT.append((f"E6 test 2, c = {c:g}", f"per-token |delta| learned vs override: max rel diff "
                               f"{((nl - nr).abs() / nl).max().item():.2e} over {nl.numel()} tokens"))
            assert torch.allclose(nl, nr, rtol=1e-5, atol=0), (c, ((nl - nr).abs() / nl).max().item())
            # same scalar c gamma (a^T m_n) at every token, different direction
            cos_r = (dr @ r.double()) / (nr * r.double().norm())
            cos_b = (dl @ synth.b.double()) / (nl * synth.b.double().norm())
            assert torch.allclose(cos_r.abs(), torch.ones_like(cos_r), atol=1e-6)
            assert torch.allclose(cos_b.abs(), torch.ones_like(cos_b), atol=1e-6)
            assert (cos_r.sign() == cos_b.sign()).all()
    hook.capture = None


def test_kl_self_is_zero_with_override(small_model, synth):
    from emphase import e6
    from emphase.model import ModelSpec, RankOneHook
    from emphase.sample import sample_node
    from emphase.score import score_node

    model, tok = small_model
    r = e6.write_vector(synth.b, e6.random_direction(5, synth.b.shape[0]))
    spec = ModelSpec(synth, 3.0, write=r)
    qs = dict(list(probe_questions().items())[:2])
    hook = RankOneHook(model)
    comps = sample_node(model, tok, hook, spec, qs, n_per_prompt=4, seed=3, max_new_tokens=MAX_NEW,
                        prompts_per_batch=2)
    df = score_node(model, hook, comps, spec, {"self": spec, "same": ModelSpec(synth, 3.0, write=r),
                                               "learned": ModelSpec(synth, 3.0)}, micro_batch=4)
    for name in ("self", "same"):
        assert (df[f"kl_{name}"] == 0).all() and (df[f"naive_{name}"] == 0).all()
    assert (df["kl_learned"] > 0).all()  # the override is a different model


class _LSource:
    """The 'E4 node' of the L arm: samples from the learned node with their stored scores."""

    def __init__(self, model, tok, adapters, questions, root):
        self.args = (model, tok, adapters, questions)
        self.root = root

    def samples(self, t, c):
        from emphase.model import ModelSpec, RankOneHook
        from emphase.sample import sample_node
        from emphase.score import score_node

        model, tok, adapters, qs = self.args
        hook = RankOneHook(model)
        spec = ModelSpec(adapters[t], c)
        comps = sample_node(model, tok, hook, spec, qs, n_per_prompt=2, seed=11,
                            max_new_tokens=12, prompts_per_batch=4)
        sc = score_node(model, hook, comps, spec, {}, micro_batch=8)
        sc["prompt_ids"] = [x.prompt_ids for x in comps]
        sc["completion_ids"] = [x.completion_ids for x in comps]
        f = self.root / "data" / "nodes" / "medical" / f"t{t:04d}_c{c:g}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"stand-in for the E4 node file")
        return sc, [f]


def test_process_node_end_to_end(small_model, synth, tmp_path):
    from emphase import e6, nodeio
    from emphase.model import RankOneHook

    model, tok = small_model
    qs = probe_questions()
    adapters = {140: replace(synth, step=140)}
    u = e6.random_direction(20261207, synth.b.shape[0])
    be = e6.TorchBackend(model, tok, RankOneHook(model), adapters, {2: u}, qs,
                         score_dtype="fp32", max_new=12, prompts_per_batch=4, gen_batch_size=16,
                         micro_batch=8, check_max_rows=8,
                         meta={"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "gpu": "cpu",
                               "dtype": "fp32", "versions": {}, **e6.git_info(tmp_path)},
                         directions_sha256="test", direction_seeds={2: 20261207})
    shape = e6.Shape(tuple(qs), n=2, n_kl=1, max_new=12, score_dtype="fp32")
    src = _LSource(model, tok, adapters, qs, tmp_path)
    r, l = e6.Node("medical", 140, 4.0, 2), e6.Node("medical", 140, 4.0, None)
    ev_r = e6.process_node(r, be, tmp_path, shape, src)
    ev_l = e6.process_node(l, be, tmp_path, shape, src)
    for node in (r, l):
        assert e6.file_problems(node, e6.node_file(node, tmp_path), shape) == []
    mr = nodeio.read_meta(e6.node_file(r, tmp_path))
    assert mr["stream"] == "e6-r2" and mr["direction_seed"] == 20261207 and mr["arm"] == "r2"
    assert mr["norm_r"] == pytest.approx(mr["norm_b"], rel=1e-6)
    assert mr["cos_u_b"] == pytest.approx(e6.cosine(u, synth.b.double().numpy()))
    assert mr["adapter_layer"] == synth.layer and mr["score_precision"]["mode"] == "fp32"
    assert mr["sampler_check"]["passed"] and mr["gpu"] == "cpu"
    df = pd.read_parquet(e6.node_file(r, tmp_path))
    sc = df[df["sample_id"] < 1]
    assert len(df) == 2 * len(qs) and len(sc) == len(qs) and (sc["kl_base"] > 0).all()
    assert ev_r["kl_base_q"] > 0 and ev_l["kl_base_q"] > 0
    # the L file rescored the learned node's samples: same logp_self / entropy as stored
    assert max(ev_l["self_check"].values()) < 1e-4
