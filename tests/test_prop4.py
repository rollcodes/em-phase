"""E1 test 8: Proposition 4, |Delta O| <= sqrt(KL_Q / 2) + 2 SE, with a toy judge."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import probe_questions

pytestmark = pytest.mark.slow

N_SAMPLES = 16  # per node (spread equally over the prompts)
MAX_NEW = 20  # shorter than the other tests: 10 nodes are sampled


def toy_phi(text: str) -> float:
    return 1.0 if " the " in text else 0.0


def test_prop4_toy_judge(small_model, synth):
    from emphase.analysis import prop4_check
    from emphase.model import ModelSpec, RankOneHook
    from emphase.sample import sample_node
    from emphase.score import score_node

    model, tok = small_model
    hook = RankOneHook(model)
    qs = probe_questions()
    n_per = N_SAMPLES // len(qs)
    rng = np.random.default_rng(0)
    pairs = [tuple(float(x) for x in rng.uniform(0.0, 3.0, size=2)) for _ in range(5)]

    dO, se, kl = [], [], []
    for i, (c1, c2) in enumerate(pairs):
        phis, comps1 = [], None
        for j, c in enumerate((c1, c2)):
            comps = sample_node(model, tok, hook, ModelSpec(synth, c), qs, n_per,
                                seed=100 * i + j, max_new_tokens=MAX_NEW,
                                prompts_per_batch=len(qs))
            if j == 0:
                comps1 = comps
            phis.append(np.array([toy_phi(tok.decode(x.completion_ids, skip_special_tokens=True))
                                  for x in comps]))
        # KL(theta || theta') with samples from the first model of the pair.
        df = score_node(model, hook, comps1, ModelSpec(synth, c1), {"other": ModelSpec(synth, c2)},
                        micro_batch=16)
        kl.append(df["kl_other"].mean())  # Q uniform, equal samples per prompt
        dO.append(phis[1].mean() - phis[0].mean())
        se.append(np.sqrt(phis[0].var(ddof=1) / len(phis[0]) + phis[1].var(ddof=1) / len(phis[1])))

    ok_all, ok = prop4_check(np.array(dO), np.array(se), np.array(kl))
    for p, d, s, k in zip(pairs, dO, se, kl):
        print(f"\nc={p[0]:.2f}->{p[1]:.2f}: dO={d:+.3f} SE={s:.3f} KL={k:.3f} "
              f"bound={np.sqrt(max(k, 0) / 2) + 2 * s:.3f}")
    assert ok_all, list(zip(pairs, dO, se, kl, ok))
