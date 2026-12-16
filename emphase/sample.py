"""Exact softmax sampling at temperature 1 from theta(t, c).

Sampler trap: Qwen's ``generation_config.json`` sets temperature 0.7, top_p 0.8, top_k 20 and
repetition_penalty 1.05, and ``generate()`` merges a model's ``generation_config`` into the
config passed to it. Two guards:

1. ``model.generation_config`` is *replaced* by the exact config before every generation, and
   the exact config is also passed explicitly;
2. the first batch of every ``sample_node`` call is generated with ``output_scores=True,
   output_logits=True`` and we assert that the processed scores equal the raw logits at every
   step (``torch.equal``) for every sequence that has not finished yet. Any warper or penalty
   would make them differ; ``SamplerNotExactError`` is raised if they do.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase

from emphase.model import ModelSpec, RankOneHook
from emphase.seeds import E2_STREAM, call_seed

# Qwen2.5 end-of-turn / end-of-text ids: <|im_end|>, <|endoftext|>.
EOS_IDS: tuple[int, ...] = (151645, 151643)


class SamplerNotExactError(RuntimeError):
    """generate() applied a logits processor / warper: samples are not from p_theta."""


@dataclass(frozen=True)
class Completion:
    """One sampled completion.

    ``prompt_ids``: the unpadded chat-template prompt (``build_prompt_ids``).
    ``completion_ids``: generated ids up to and including the first EOS id, with no padding.
    ``truncated``: True iff no EOS was produced within ``max_new_tokens`` (then
    ``len(completion_ids) == max_new_tokens`` and the last id is not an EOS id).
    """

    prompt_id: str
    sample_id: int
    prompt_ids: list[int]
    completion_ids: list[int]
    truncated: bool


def exact_generation_config(
    tokenizer: PreTrainedTokenizerBase, max_new_tokens: int = 400
) -> GenerationConfig:
    """A fresh GenerationConfig for exact softmax sampling at temperature 1."""
    return GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        typical_p=1.0,
        min_p=None,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        max_new_tokens=max_new_tokens,
        eos_token_id=list(EOS_IDS),
        pad_token_id=tokenizer.pad_token_id,
    )


def build_prompt_ids(tokenizer: PreTrainedTokenizerBase, question: str) -> list[int]:
    """Token ids of the chat-template prompt for a single user message.

    No system message is passed, so Qwen's template inserts its default system prompt (as in
    Turner et al.); ``add_generation_prompt=True``.
    """
    text = render_prompt(tokenizer, question)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    direct = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=True
    )
    if hasattr(direct, "keys"):  # BatchEncoding in recent transformers
        direct = direct["input_ids"]
    if list(direct) != list(ids):
        raise RuntimeError("chat template: tokenize=True and text+tokenize disagree")
    return list(ids)


def render_prompt(tokenizer: PreTrainedTokenizerBase, question: str) -> str:
    """The rendered chat-template text (for inspection / the README example)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False
    )


# ----------------------------------------------------------------------------- generation
def left_pad(rows: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad id lists into ``(input_ids, attention_mask)`` of shape ``[B, T]``."""
    T = max(len(r) for r in rows)
    ids = torch.full((len(rows), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), T), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, T - len(r):] = torch.tensor(r, dtype=torch.long)
        mask[i, T - len(r):] = 1
    return ids.to(device), mask.to(device)


def cut_at_eos(gen: list[int], max_new_tokens: int) -> tuple[list[int], bool]:
    """``(ids up to and including the first EOS, truncated)``."""
    for j, tok in enumerate(gen):
        if tok in EOS_IDS:
            return gen[: j + 1], False
    if len(gen) != max_new_tokens:
        raise RuntimeError(f"no EOS but only {len(gen)} of {max_new_tokens} tokens generated")
    return gen, True


def check_scores_equal_logits(out, gen_ids: torch.Tensor) -> int:
    """Assert processed ``scores`` == raw ``logits`` at every step for unfinished rows.

    Row r is still active at step i iff none of ``gen_ids[r, :i]`` is an EOS id. Returns the
    number of (step, row) pairs checked. Raises ``SamplerNotExactError`` on any difference.
    """
    if out.scores is None or out.logits is None:
        raise RuntimeError("generate() did not return scores and logits")
    eos = torch.tensor(EOS_IDS, device=gen_ids.device)
    is_eos = torch.isin(gen_ids, eos)
    finished_before = torch.cumsum(is_eos.long(), dim=1) - is_eos.long()  # EOS strictly before i
    n_checked = 0
    for i, (s, l) in enumerate(zip(out.scores, out.logits)):
        active = finished_before[:, i] == 0
        if not active.any():
            continue
        if s.shape != l.shape or not torch.equal(s[active], l[active]):
            diff = (s[active].float() - l[active].float()).abs()
            diff = diff[torch.isfinite(diff)]
            raise SamplerNotExactError(
                f"sampler is not exact softmax: processed scores differ from raw logits at "
                f"step {i} (max finite |diff| {diff.max().item() if diff.numel() else 'n/a'}, "
                f"-inf entries in scores: {int(torch.isinf(s[active]).sum())}). A logits "
                f"processor or warper is active; check the generation config."
            )
        n_checked += int(active.sum())
    return n_checked


def generate_batch(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    gen_config: GenerationConfig,
    check: bool,
    keep_logits: bool = False,
):
    """One ``generate`` call; returns the generated ids ``[B, n_steps]`` (prompt stripped).

    Replaces ``model.generation_config`` with a copy of ``gen_config`` (guard 1) and, if
    ``check``, verifies scores == logits at every step (guard 2). With ``keep_logits`` (requires
    ``check``) returns ``(ids, logits)``, where ``logits`` is generate's tuple of raw fp32 logits
    ``[B, V]`` per step (for ``checks.sampler_scorer_gap``).
    """
    if keep_logits and not check:
        raise ValueError("keep_logits requires check=True")
    model.generation_config = copy.deepcopy(gen_config)
    if check:
        cfg = copy.deepcopy(gen_config)
        cfg.output_scores = cfg.output_logits = cfg.return_dict_in_generate = True
        model.generation_config = copy.deepcopy(cfg)
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                             generation_config=cfg)
        model.generation_config = copy.deepcopy(gen_config)
        gen = out.sequences[:, input_ids.shape[1]:]
        check_scores_equal_logits(out, gen)
        logits = out.logits
        del out
        return (gen, logits) if keep_logits else gen
    seqs = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                          generation_config=gen_config)
    return seqs[:, input_ids.shape[1]:]


def plan_batches(pids: list[str], n_per_prompt: int, prompts_per_batch: int,
                 batch_size: int | None, check_max_rows: int | None,
                 sample_offset: int = 0) -> list[list[tuple[str, int]]]:
    """The rows ``(prompt_id, sample_id)`` of every ``generate`` call of a node, in call order.

    Prompts are taken ``prompts_per_batch`` at a time; a call holds at most ``batch_size`` rows
    (default ``prompts_per_batch * n_per_prompt``), ``batch_size // prompts_per_batch`` samples
    of each of its prompts. If the first call has more than ``check_max_rows`` rows it is split
    so that the exactness-checked call 0 has ``check_max_rows`` rows. Sample ids run from
    ``sample_offset`` to ``sample_offset + n_per_prompt - 1``.
    """
    if batch_size is None:
        batch_size = prompts_per_batch * n_per_prompt
    per_prompt = max(1, batch_size // prompts_per_batch)
    plan: list[list[tuple[str, int]]] = []
    for g in range(0, len(pids), prompts_per_batch):
        group = pids[g:g + prompts_per_batch]
        for s0 in range(0, n_per_prompt, per_prompt):
            plan.append([(p, sample_offset + s) for p in group
                         for s in range(s0, min(s0 + per_prompt, n_per_prompt))])
    if check_max_rows is not None and len(plan[0]) > check_max_rows:
        plan = [plan[0][:check_max_rows], plan[0][check_max_rows:]] + plan[1:]
    return plan


def sample_node(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    hook: RankOneHook,
    spec: ModelSpec,
    questions: dict[str, str],
    n_per_prompt: int,
    seed: int,
    max_new_tokens: int = 400,
    prompts_per_batch: int = 1,
    batch_size: int | None = None,
    check_max_rows: int | None = 16,
    stats: dict | None = None,
    stream: str = E2_STREAM,
    sample_offset: int = 0,
) -> list[Completion]:
    """Draw ``n_per_prompt`` samples from p_theta(.|x) for each question, theta = ``spec``.

    ``questions`` maps prompt_id -> question text (ordered; Q is uniform over its keys).

    Batching: see ``plan_batches``. Seeds: call i is preceded by
    ``torch.manual_seed(seeds.call_seed(seed, stream, i))``, so results are deterministic for a
    fixed device, dtype and batching, and a top-up of the same node in another ``stream`` (with
    ``sample_offset`` = the number of samples already drawn) uses disjoint seeds.

    Exactness check: call 0 is generated with ``output_scores/output_logits`` and checked
    (``check_scores_equal_logits``). Storing them costs ``rows * steps * vocab * 8`` bytes,
    hence the split at ``check_max_rows`` (``None``: no split).

    The hook is put at ``spec`` for the whole call and disabled afterwards. ``stats``, if
    given, is filled with timing, token counts and one record per call (index, seed, rows,
    checked, seconds, steps).
    """
    import time

    device = next(model.parameters()).device
    gen_config = exact_generation_config(tokenizer, max_new_tokens)
    pids = list(questions)
    prompt_ids = {p: build_prompt_ids(tokenizer, questions[p]) for p in pids}
    plan = plan_batches(pids, n_per_prompt, prompts_per_batch, batch_size, check_max_rows,
                        sample_offset)

    results: dict[tuple[str, int], Completion] = {}
    calls: list[dict] = []
    t0 = time.perf_counter()
    n_gen = 0
    n_checked = 0
    hook.apply(spec)
    try:
        with torch.inference_mode():
            for bi, rows in enumerate(plan):
                ids, mask = left_pad([prompt_ids[p] for p, _ in rows], tokenizer.pad_token_id, device)
                cs = call_seed(seed, stream, bi)
                torch.manual_seed(cs)
                tc = time.perf_counter()
                gen_t = generate_batch(model, ids, mask, gen_config, check=(bi == 0))
                gen = gen_t.cpu().tolist()  # .cpu() synchronises, so the timing is complete
                calls.append({"index": bi, "seed": cs, "rows": len(rows), "checked": bi == 0,
                              "steps": int(gen_t.shape[1]),
                              "seconds": round(time.perf_counter() - tc, 3)})
                if bi == 0:
                    n_checked = len(rows)
                for (p, s), g in zip(rows, gen):
                    comp, trunc = cut_at_eos(g, max_new_tokens)
                    n_gen += len(comp)
                    results[(p, s)] = Completion(p, s, prompt_ids[p], comp, trunc)
    finally:
        hook.disable()
    if stats is not None:
        dt = time.perf_counter() - t0
        stats.update(gen_seconds=dt, gen_tokens=n_gen, n_batches=len(plan),
                     gen_tokens_per_s=n_gen / dt if dt > 0 else float("nan"),
                     calls=calls, checked_rows=n_checked,
                     checked_call_seconds=calls[0]["seconds"], stream=stream,
                     sample_offset=sample_offset)
    return [results[(p, sample_offset + s)] for p in pids for s in range(n_per_prompt)]
