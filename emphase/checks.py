"""Sampler-scorer consistency: does the scorer assign each sampled token the log-probability
the sampler drew it with? This is the direct test of position alignment (an off-by-one in
``score.pack`` would pass the padding-invariance and KL(theta||theta) = 0 tests).

Used by slow test 9 (0.5B, fp32, must agree within 1e-4 per sequence) and by
``scripts/smoke_14b.py`` (14B, bf16, report only).
"""

from __future__ import annotations

import numpy as np
import torch

from emphase.model import ModelSpec, RankOneHook
from emphase.precision import scoring_precision
from emphase.sample import (Completion, build_prompt_ids, cut_at_eos, exact_generation_config,
                            generate_batch, left_pad)
from emphase.score import POSITION_CHUNK, forward_logits, micro_batches, pack, score_node


def sampler_token_logprobs(step_logits, gen_ids: torch.Tensor,
                           lengths: list[int]) -> list[torch.Tensor]:
    """Per row r, ``log softmax(logits_n)[y_n]`` for n < lengths[r] (float64, CPU).

    ``step_logits``: generate's tuple of raw logits ``[B, V]``, one per step;
    ``gen_ids``: ``[B, n_steps]`` generated ids.
    """
    steps = max(lengths)
    cols = []
    for i in range(steps):
        lp = torch.log_softmax(step_logits[i].float(), dim=-1)
        cols.append(lp.gather(1, gen_ids[:, i:i + 1].to(lp.device))[:, 0].double().cpu())
    mat = torch.stack(cols, dim=1)  # [B, steps]
    return [mat[r, :n].clone() for r, n in enumerate(lengths)]


def scorer_token_logprobs(model, hook: RankOneHook, completions: list[Completion],
                          spec: ModelSpec, micro_batch: int = 16) -> list[torch.Tensor]:
    """Per completion, the scorer's ``log pi_n(y_n)`` at every completion position (float64,
    CPU), via the same ``pack`` / ``forward_logits`` path as ``score_node``."""
    device = next(model.parameters()).device
    out: list[torch.Tensor | None] = [None] * len(completions)
    try:
        with torch.inference_mode():
            hook.apply(spec)
            for idx in micro_batches(completions, micro_batch):
                batch = pack([completions[i] for i in idx], device)
                z = forward_logits(model, batch)
                parts = []
                for s in range(0, len(batch.rows), POSITION_CHUNK):
                    sl = slice(s, s + POSITION_CHUNK)
                    lp = torch.log_softmax(z[batch.rows[sl], batch.pos[sl]].float(), -1)
                    parts.append(lp.gather(1, batch.targets[sl, None])[:, 0].double().cpu())
                lp_y = torch.cat(parts)
                rows = batch.rows.cpu()
                for j, i in enumerate(idx):
                    out[i] = lp_y[rows == j].clone()
                del z
    finally:
        hook.disable()
    return out  # type: ignore[return-value]


def sampler_scorer_gap(model, tok, hook: RankOneHook, spec: ModelSpec,
                       questions: dict[str, str], n_per_prompt: int, seed: int,
                       max_new_tokens: int, prompts_per_batch: int = 2,
                       micro_batch: int = 16, score_mode: str = "bf16") -> dict:
    """Generate one exactness-checked batch (the first ``prompts_per_batch`` prompts x
    ``n_per_prompt``, left-padded), keep generate's raw logits, and compare per sequence

        sum_n log softmax(logits_n)[y_n]   (completion tokens, EOS included)

    with ``logp_self`` from ``score_node`` on the same token ids. Also per token, against the
    scorer path's log-probabilities. Returns a dict of differences (and the completions).
    """
    device = next(model.parameters()).device
    pids = list(questions)[:prompts_per_batch]
    p_ids = {p: build_prompt_ids(tok, questions[p]) for p in pids}
    rows = [(p, s) for p in pids for s in range(n_per_prompt)]
    ids, mask = left_pad([p_ids[p] for p, _ in rows], tok.pad_token_id, device)
    cfg = exact_generation_config(tok, max_new_tokens)
    hook.apply(spec)
    try:
        with torch.inference_mode():
            torch.manual_seed(seed)
            gen, logits = generate_batch(model, ids, mask, cfg, check=True, keep_logits=True)
    finally:
        hook.disable()
    comps = []
    for (p, s), g in zip(rows, gen.cpu().tolist()):
        c, tr = cut_at_eos(g, max_new_tokens)
        comps.append(Completion(p, s, p_ids[p], c, tr))
    lengths = [len(c.completion_ids) for c in comps]
    lp_gen = sampler_token_logprobs(logits, gen, lengths)
    del logits
    with scoring_precision(model, score_mode):  # bf16: no-op; fp32: strict fp32 scoring
        df = score_node(model, hook, comps, spec, {}, micro_batch=micro_batch)
        lp_sc = scorer_token_logprobs(model, hook, comps, spec, micro_batch=micro_batch)
    seq_gen = np.array([float(x.sum()) for x in lp_gen])
    seq_diff = np.abs(seq_gen - df["logp_self"].to_numpy())
    tok_diff = torch.cat([(a - b).abs() for a, b in zip(lp_gen, lp_sc)]).numpy()
    return {
        "score_mode": score_mode, "n_seqs": len(comps), "n_tokens": int(sum(lengths)),
        "prompt_lengths": sorted({len(v) for v in p_ids.values()}),
        "mean_len": float(np.mean(lengths)), "n_truncated": int(sum(c.truncated for c in comps)),
        "seq_abs_diff_max": float(seq_diff.max()), "seq_abs_diff_mean": float(seq_diff.mean()),
        "tok_abs_diff_max": float(tok_diff.max()), "tok_abs_diff_mean": float(tok_diff.mean()),
        "seq_abs_diff": seq_diff.tolist(), "completions": comps,
    }
