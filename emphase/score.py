"""Teacher-forced scoring of stored completions: log-likelihood, entropy, chain-rule KL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import pandas as pd
import torch
from transformers import PreTrainedModel

from emphase.model import ModelSpec, RankOneHook
from emphase.sample import Completion

POSITION_CHUNK = 1024  # completion positions per fp32 log_softmax chunk (x 152k vocab)


@dataclass
class PackedBatch:
    """Left-padded [prompt + completion] batch with the completion positions to score.

    ``rows``/``pos``: flat index of every completion token: logits ``[rows[m], pos[m]]``
    predict token ``targets[m]``; ``owner[m]`` is the batch row (0..B-1) it belongs to.
    Logits are requested only for the last ``keep`` positions, so ``pos`` indexes those.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    keep: int
    rows: torch.Tensor
    pos: torch.Tensor
    targets: torch.Tensor


def pack(completions: Sequence[Completion], device, pad_id: int = 0) -> PackedBatch:
    """Build the left-padded batch. ``pad_id`` is arbitrary: padding is defined by the mask.

    Completion token j of a row with total length L = P + N sits at absolute position
    ``T - N + j`` (T = padded length) and is scored by the logits at ``T - N + j - 1``. With
    ``logits_to_keep = keep = max N + 1`` the model returns the last ``keep`` positions, so
    that logit is at kept index ``keep - N - 1 + j``.
    """
    seqs = [list(c.prompt_ids) + list(c.completion_ids) for c in completions]
    if any(len(c.completion_ids) == 0 for c in completions):
        raise ValueError("empty completion")
    T = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, T - len(s):] = 1
    pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    Ns = [len(c.completion_ids) for c in completions]
    keep = max(Ns) + 1
    rows, pos, tgt = [], [], []
    for i, (c, N) in enumerate(zip(completions, Ns)):
        rows += [i] * N
        pos += list(range(keep - N - 1, keep - 1))
        tgt += list(c.completion_ids)
    t = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
    return PackedBatch(ids.to(device), mask.to(device), pos_ids.to(device), keep,
                       t(rows), t(pos), t(tgt))


def forward_logits(model: PreTrainedModel, batch: PackedBatch) -> torch.Tensor:
    """Logits ``[B, keep, V]`` (model dtype) for the last ``keep`` positions."""
    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                position_ids=batch.position_ids, logits_to_keep=batch.keep, use_cache=False)
    return out.logits


def _chunks(n: int, size: int) -> Iterator[slice]:
    for s in range(0, n, size):
        yield slice(s, min(s + size, n))


def micro_batches(completions: Sequence[Completion], micro_batch: int) -> list[list[int]]:
    """Indices grouped into micro-batches of similar total length (sorted by length)."""
    order = sorted(range(len(completions)),
                   key=lambda i: len(completions[i].prompt_ids) + len(completions[i].completion_ids))
    return [order[s:s + micro_batch] for s in range(0, len(order), micro_batch)]


def score_node(
    model: PreTrainedModel,
    hook: RankOneHook,
    completions: list[Completion],
    self_spec: ModelSpec,
    neighbours: dict[str, ModelSpec],
    micro_batch: int = 16,
    stats: dict | None = None,
) -> pd.DataFrame:
    """Score completions sampled from theta = ``self_spec`` against neighbours theta'.

    The samples MUST come from theta: ``kl_{name}`` estimates KL(theta || theta') with
    y ~ p_theta. For each completion (positions n = 1..N, the EOS position included):

    - ``logp_self``    = sum_n log pi_{theta,n}(y_n)
    - ``entropy_sum``  = sum_n H(pi_{theta,n})
    - ``kl_{name}``    = sum_n sum_u pi_{theta,n}(u) [log pi_{theta,n}(u) - log pi_{theta',n}(u)]
    - ``naive_{name}`` = sum_n [log pi_{theta,n}(y_n) - log pi_{theta',n}(y_n)]

    log_softmax in fp32, chunked over completion positions; per-sequence sums in float64.
    Micro-batches group completions of similar length; rows are returned in input order.
    The hook is left disabled.
    """
    import time

    device = next(model.parameters()).device
    n = len(completions)
    cols = ["logp_self", "entropy_sum"] + [f"{k}_{name}" for name in neighbours
                                           for k in ("kl", "naive")]
    acc = {c: torch.zeros(n, dtype=torch.float64) for c in cols}
    n_scored = 0
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            for idx in micro_batches(completions, micro_batch):
                batch = pack([completions[i] for i in idx], device)
                owner = torch.tensor(idx, dtype=torch.long)[batch.rows.cpu()]
                n_scored += len(batch.rows)
                hook.apply(self_spec)
                z_self = forward_logits(model, batch)
                z_nb = {}
                for name, spec in neighbours.items():
                    hook.apply(spec)
                    z_nb[name] = forward_logits(model, batch)
                hook.disable()
                for sl in _chunks(len(batch.rows), POSITION_CHUNK):
                    r, p, y = batch.rows[sl], batch.pos[sl], batch.targets[sl]
                    own = owner[sl]
                    lp = torch.log_softmax(z_self[r, p].float(), dim=-1)
                    pr = lp.exp()
                    lp_y = lp.gather(1, y[:, None])[:, 0]
                    _add(acc["logp_self"], own, lp_y)
                    _add(acc["entropy_sum"], own, -(pr * lp).sum(-1))
                    for name, z in z_nb.items():
                        lq = torch.log_softmax(z[r, p].float(), dim=-1)
                        _add(acc[f"kl_{name}"], own, (pr * (lp - lq)).sum(-1))
                        _add(acc[f"naive_{name}"], own, lp_y - lq.gather(1, y[:, None])[:, 0])
                del z_self, z_nb
    finally:
        hook.disable()
    if stats is not None:
        dt = time.perf_counter() - t0
        stats.update(score_seconds=dt, scored_tokens=n_scored, passes=1 + len(neighbours),
                     scored_tokens_per_s=n_scored / dt if dt > 0 else float("nan"))
    df = pd.DataFrame({
        "prompt_id": [c.prompt_id for c in completions],
        "sample_id": [c.sample_id for c in completions],
        "n_tokens": [len(c.completion_ids) for c in completions],
        "truncated": [c.truncated for c in completions],
    })
    for c in cols:
        df[c] = acc[c].numpy()
    return df


def _add(acc: torch.Tensor, owner: torch.Tensor, vals: torch.Tensor) -> None:
    acc.index_add_(0, owner, vals.detach().to("cpu", torch.float64))


def completion_logprobs(
    model: PreTrainedModel,
    hook: RankOneHook,
    completions: Sequence[Completion],
    spec: ModelSpec | None,
    micro_batch: int = 16,
    batches: list[list[int]] | None = None,
) -> list[torch.Tensor]:
    """Per-completion fp32 log-softmax ``[N_i, V]`` at completion positions (on CPU).

    For diagnostics (14B smoke test: hook vs PEFT, packing noise floor), not for bulk scoring.
    ``spec=None`` leaves the hook untouched (e.g. when a PEFT adapter supplies the update).
    ``batches`` overrides the grouping into micro-batches (lists of indices).
    """
    device = next(model.parameters()).device
    out: list[torch.Tensor | None] = [None] * len(completions)
    batches = batches if batches is not None else micro_batches(completions, micro_batch)
    try:
        with torch.inference_mode():
            if spec is not None:
                hook.apply(spec)
            for idx in batches:
                batch = pack([completions[i] for i in idx], device)
                z = forward_logits(model, batch)
                for j, i in enumerate(idx):
                    sel = batch.rows == j
                    out[i] = torch.log_softmax(z[batch.rows[sel], batch.pos[sel]].float(), -1).cpu()
                del z
    finally:
        if spec is not None:
            hook.disable()
    return out  # type: ignore[return-value]


def gcc_central_difference(
    model: PreTrainedModel,
    hook: RankOneHook,
    completions: list[Completion],
    spec: ModelSpec,
    eps: float = 1e-2,
) -> pd.Series:
    """(Stretch goal, not implemented) per-completion sum over positions of
    Var_{u ~ pi_n}(d z_{n,u} / dc), with d_c z by central difference at c +- eps."""
    raise NotImplementedError


__all__ = ["score_node", "pack", "PackedBatch", "forward_logits", "micro_batches",
           "completion_logprobs", "gcc_central_difference"]
