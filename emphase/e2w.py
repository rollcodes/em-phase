"""E2w: E2's medical c = 1 completions scored under other checkpoints (README §10, "E2w").

Exploratory and post-freeze. Nothing here is used by E0-E6.

Scoring path. Per micro-batch (E2's grouping, ``score.micro_batches``) and checkpoint, the
per-token log-probs of the sampled tokens are computed exactly as ``score.score_node`` computes
``logp_self``: ``score.pack``, ``score.forward_logits``, fp32 ``log_softmax`` over chunks of
``POSITION_CHUNK`` positions, then ``gather``. The model is in strict fp32
(``precision.scoring_precision(model, "fp32")``, set by the caller).

Layer-L shortcut (README §10, "E2w amendments", items 2-3). The rank-1 adapter changes only the
output of layer L's down-projection, so the forward up to that point is the same for every
checkpoint. ``prefix_cache`` runs the base model once per micro-batch up to layer L's
down-projection and stores its input ``x``, the residual stream ``h_attn`` entering the MLP
(the input of ``post_attention_layernorm``) and the base output ``W_down x``. Nothing that depends
on the checkpoint is stored. ``Shortcut`` then makes layers 0..L-1 pass their input through and
layer L return ``h_attn + (W_down x + delta_t)``, where ``delta_t`` and the rounding come from
``RankOneHook._hook`` itself; layers L+1.., the final norm and the LM head run through the
model's own forward (same mask, rotary embeddings and ``logits_to_keep``). ``h_attn`` and
``W_down x`` are kept apart so that the additions happen in the hook path's order; with
``split_residual=False`` their sum is cached instead, ``(h_attn + W_down x) + delta_t``, which
differs at fp32 round-off (kept only for the laptop test that measures this).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch

from emphase import nodeio
from emphase.model import ModelSpec, RankOneHook
from emphase.sample import Completion
from emphase.score import POSITION_CHUNK, _chunks, forward_logits, micro_batches, pack

RUN = "medical"
C = 1.0
NODES_SUBDIR = "medical_e2w"
PHASE_OFFSETS: dict[int, tuple[int, int]] = {1: (0, 7), 2: (8, 19)}  # |i - k|, inclusive
GATE_T = 190
GATE_TARGETS = (190, 195, 285)
TOL = 1e-4  # nats per sequence (E1 tests 5 and 9); shortcut and reproduction gates
MICRO_BATCH = 8  # E2's compute.score_micro_batch: the gate reuses E2's own micro-batches
SOURCES_MANIFEST = Path("data") / "e2w" / "e2_sources.json"  # relative to the repo (committed)
N_PER_PROMPT = 16


# ----------------------------------------------------------------------------- grid and files
def phase_targets(i: int, n: int, phase: int,
                  offsets: dict[int, tuple[int, int]] = PHASE_OFFSETS) -> list[int]:
    """Indices k of the nodes node i is scored under in ``phase`` (``lo <= |i - k| <= hi``)."""
    lo, hi = offsets[phase]
    return [k for k in range(n) if lo <= abs(i - k) <= hi]


def out_path(root: str | Path, t: int, phase: int) -> Path:
    """``data/nodes/medical_e2w/t{t:04d}_c1.e2w-p{phase}.parquet`` (a cols part, own directory)."""
    return Path(root) / "data" / "nodes" / NODES_SUBDIR / f"t{int(t):04d}_c1.e2w-p{int(phase)}.parquet"


def lp_col(t: int) -> str:
    """Column of per-token log-probs under checkpoint t: ``lp_t{t:04d}`` (list<float32>)."""
    return f"lp_t{int(t):04d}"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source(path: str | Path) -> tuple[list[Completion], pd.DataFrame, dict]:
    """E2 node file -> (completions in file order, score table without token ids, metadata).
    File order is E2's ``sample_node`` order, so ``micro_batches`` regroups exactly as E2 did."""
    df, meta = nodeio.read_node(path)
    comps = [Completion(r.prompt_id, int(r.sample_id), [int(x) for x in r.prompt_ids],
                        [int(x) for x in r.completion_ids], bool(r.truncated))
             for r in df.itertuples(index=False)]
    return comps, df.drop(columns=["prompt_ids", "completion_ids"]).reset_index(drop=True), meta


# ----------------------------------------------------------------------------- shortcut
class _StopForward(Exception):
    """Raised by the prefix hook once layer L's down-projection has run."""


@dataclass
class PrefixCache:
    h_attn: torch.Tensor    # [B, T, d]: residual stream entering layer L's MLP
    base_out: torch.Tensor  # [B, T, d]: W_down x, the base down-projection's output
    x: torch.Tensor         # [B, T, k]: the down-projection's input


def prefix_cache(model, batch, layer: int) -> PrefixCache:
    """Base-model forward of ``batch`` up to layer ``layer``'s down-projection; the rest of the
    forward is skipped. The caller must have disabled every rank-1 hook."""
    lyr = model.model.layers[layer]
    got: dict[str, torch.Tensor] = {}

    def ln_pre(_mod, args):
        got["h_attn"] = args[0]

    def down_pre(_mod, args):
        got["x"] = args[0]

    def down_post(_mod, _args, out):
        got["base_out"] = out
        raise _StopForward

    handles = [lyr.post_attention_layernorm.register_forward_pre_hook(ln_pre),
               lyr.mlp.down_proj.register_forward_pre_hook(down_pre),
               lyr.mlp.down_proj.register_forward_hook(down_post)]
    try:
        forward_logits(model, batch)
        raise RuntimeError("the forward never reached the down-projection of layer "
                           f"{layer}")
    except _StopForward:
        pass
    finally:
        for h in handles:
            h.remove()
    return PrefixCache(got["h_attn"], got["base_out"], got["x"])


def _passthrough(hidden_states, *args, **kwargs):
    return hidden_states


class Shortcut:
    """While active, ``model(...)`` replays layer ``layer`` from ``self.cache`` (set per
    micro-batch) and skips the layers before it. The rank-1 term is the one ``hook`` is set to
    (``hook.apply(spec)`` per checkpoint; a disabled hook means the base model)."""

    def __init__(self, model, layer: int, hook: RankOneHook, split_residual: bool = True) -> None:
        self.model, self.layer, self.hook, self.split = model, layer, hook, split_residual
        self.cache: PrefixCache | None = None
        self._sum: torch.Tensor | None = None

    def set_cache(self, cache: PrefixCache) -> None:
        self.cache = cache
        self._sum = None if self.split else cache.h_attn + cache.base_out

    def _replay(self, hidden_states, *args, **kwargs):
        c = self.cache
        if c is None:
            raise RuntimeError("Shortcut: no cache set")
        down = self.model.model.layers[self.layer].mlp.down_proj
        on = self.hook.enabled
        if self.split:
            mlp = self.hook._hook(down, (c.x,), c.base_out) if on else c.base_out
            return c.h_attn + mlp
        return self.hook._hook(down, (c.x,), self._sum) if on else self._sum

    def __enter__(self) -> "Shortcut":
        layers = self.model.model.layers
        for i in range(self.layer):
            layers[i].forward = _passthrough
        layers[self.layer].forward = self._replay
        return self

    def __exit__(self, *exc) -> None:
        layers = self.model.model.layers
        for i in range(self.layer + 1):
            if "forward" in vars(layers[i]):
                del layers[i].forward
        self.cache = self._sum = None


# ----------------------------------------------------------------------------- scoring
def token_logprobs(z: torch.Tensor, batch, n_rows: int) -> list[np.ndarray]:
    """Per row, the fp32 log-prob of every completion token (EOS included), computed as in
    ``score.score_node`` (fp32 log_softmax over chunks of positions, then gather)."""
    vals = []
    for sl in _chunks(len(batch.rows), POSITION_CHUNK):
        r, p, y = batch.rows[sl], batch.pos[sl], batch.targets[sl]
        lp = torch.log_softmax(z[r, p].float(), dim=-1)
        vals.append(lp.gather(1, y[:, None])[:, 0].to("cpu"))
        del lp
    flat = torch.cat(vals).numpy().astype(np.float32, copy=False)
    counts = np.bincount(batch.rows.cpu().numpy(), minlength=n_rows)
    return np.split(flat, np.cumsum(counts)[:-1])


def score_batch(model, hook: RankOneHook, comps: Sequence[Completion], specs: dict,
                layer: int, mode: str = "shortcut",
                split_residual: bool = True) -> dict[object, list[np.ndarray]]:
    """Per-token log-probs of one micro-batch under every spec in ``specs`` ({name: ModelSpec}).
    ``mode``: "shortcut" (prefix once, then the suffix per spec) or "full" (E2's path: the hook
    at the spec, a whole forward per spec). The hook is left disabled."""
    device = next(model.parameters()).device
    batch = pack(comps, device)
    out: dict[object, list[np.ndarray]] = {}
    try:
        if mode == "full":
            for name, spec in specs.items():
                hook.apply(spec)
                z = forward_logits(model, batch)
                out[name] = token_logprobs(z, batch, len(comps))
                del z
        elif mode == "shortcut":
            hook.disable()
            cache = prefix_cache(model, batch, layer)
            with Shortcut(model, layer, hook, split_residual) as sc:
                sc.set_cache(cache)
                for name, spec in specs.items():
                    hook.apply(spec)
                    z = forward_logits(model, batch)
                    out[name] = token_logprobs(z, batch, len(comps))
                    del z
            del cache
        else:
            raise ValueError(f"mode must be 'shortcut' or 'full', got {mode!r}")
    finally:
        hook.disable()
    return out


def score_source(model, hook: RankOneHook, comps: Sequence[Completion], specs: dict, layer: int,
                 micro_batch: int = MICRO_BATCH, mode: str = "shortcut",
                 batches: list[list[int]] | None = None, split_residual: bool = True,
                 ) -> dict[object, list[np.ndarray | None]]:
    """``score_batch`` over E2's micro-batches of ``comps`` (or the given ``batches``, lists of
    indices). Returns {name: per-completion arrays in ``comps`` order}; None where not scored."""
    res: dict[object, list[np.ndarray | None]] = {name: [None] * len(comps) for name in specs}
    for idx in (batches if batches is not None else micro_batches(comps, micro_batch)):
        part = score_batch(model, hook, [comps[i] for i in idx], specs, layer, mode, split_residual)
        for name, arrs in part.items():
            for j, i in enumerate(idx):
                res[name][i] = arrs[j]
    return res


def seq_sums(arrs: Sequence[np.ndarray]) -> np.ndarray:
    """Sequence log-probs in float64 from per-token fp32 values."""
    return np.array([np.asarray(a, dtype=np.float64).sum() for a in arrs])


def repro_diffs(lp: dict[int, list[np.ndarray]], src: pd.DataFrame, t_self: int,
                t_next: int | None, rows: Sequence[int] | None = None) -> dict[str, float]:
    """Max |new sum - E2's stored value| at the own node (``logp_self``) and at t + 5
    (``logp_self - naive_t``), over ``rows`` (default all)."""
    rows = list(range(len(src))) if rows is None else list(rows)
    s = src.iloc[rows]
    out = {"self": float(np.max(np.abs(seq_sums([lp[t_self][i] for i in rows])
                                       - s["logp_self"].to_numpy(float))))}
    if t_next is not None and t_next in lp:
        ref = s["logp_self"].to_numpy(float) - s["naive_t"].to_numpy(float)
        out["next"] = float(np.max(np.abs(seq_sums([lp[t_next][i] for i in rows]) - ref)))
    return out


# ----------------------------------------------------------------------------- gate
def run_gate(model, hook: RankOneHook, comps: Sequence[Completion], src: pd.DataFrame,
             spec_of: Callable[[int], ModelSpec], layer: int, t_src: int = GATE_T,
             targets: Sequence[int] = GATE_TARGETS, step: int = 5,
             micro_batch: int = MICRO_BATCH, tol: float = TOL) -> dict:
    """Shortcut gate (README §10, "E2w amendments", item 3): E2's micro-batches first, middle
    and last of node ``t_src``, scored under ``targets`` by the full path and the shortcut.
    Passes iff every max |difference| of sequence log-probs is <= ``tol``: shortcut vs full at
    every target, and both paths vs E2's stored values at t_src and t_src + step."""
    import time

    mbs = micro_batches(comps, micro_batch)
    picks = sorted({0, len(mbs) // 2, len(mbs) - 1})
    batches = [mbs[j] for j in picks]
    rows = [i for b in batches for i in b]
    specs = {t: spec_of(t) for t in targets}
    timing = {}
    res = {}
    for mode in ("full", "shortcut"):
        t0 = time.perf_counter()
        res[mode] = score_source(model, hook, comps, specs, layer, micro_batch, mode, batches)
        timing[mode] = time.perf_counter() - t0
    diffs: dict[str, float] = {}
    for t in targets:
        a = seq_sums([res["full"][t][i] for i in rows])
        b = seq_sums([res["shortcut"][t][i] for i in rows])
        diffs[f"shortcut_vs_full_seq_t{t}"] = float(np.max(np.abs(a - b)))
        diffs[f"shortcut_vs_full_token_t{t}"] = float(max(
            np.max(np.abs(res["full"][t][i].astype(np.float64) - res["shortcut"][t][i])) for i in rows))
    t_next = t_src + step if (t_src + step) in specs else None
    for mode in ("full", "shortcut"):
        for k, v in repro_diffs(res[mode], src, t_src, t_next, rows).items():
            diffs[f"{mode}_vs_e2_{k}"] = v
    checked = {k: v for k, v in diffs.items() if "_token_" not in k}
    shortcut_ok = all(v <= tol for k, v in checked.items() if k.startswith("shortcut_vs_full"))
    repro_ok = all(v <= tol for k, v in checked.items() if "_vs_e2_" in k)
    n_tok = int(sum(len(comps[i].completion_ids) for i in rows))
    return {"t_src": t_src, "targets": list(targets), "micro_batches": picks,
            "n_samples": len(rows), "n_completion_tokens": n_tok, "tol": tol, "diffs": diffs,
            "max_shortcut_vs_full": max(v for k, v in checked.items()
                                        if k.startswith("shortcut_vs_full")),
            "max_vs_e2": max(v for k, v in checked.items() if "_vs_e2_" in k),
            "shortcut_ok": bool(shortcut_ok), "repro_ok": bool(repro_ok),
            "passed": bool(shortcut_ok and repro_ok),
            "seconds": timing,
            "seconds_per_seq_target": {m: timing[m] / (len(rows) * len(targets)) for m in timing}}


# ----------------------------------------------------------------------------- output files
def write_out(path: str | Path, src: pd.DataFrame, lp: dict[int, list[np.ndarray]],
              meta: dict) -> Path:
    """One file per (source node, phase): key columns, ``n_tokens`` and one list<float32>
    column per scored checkpoint, rows in E2's file order. Atomic, never overwrites."""
    df = src[["prompt_id", "sample_id", "n_tokens"]].reset_index(drop=True).copy()
    for t in sorted(lp):
        if any(a is None for a in lp[t]):
            raise ValueError(f"checkpoint {t}: not every sample was scored")
        df[lp_col(t)] = [np.asarray(a, dtype=np.float32) for a in lp[t]]
    return nodeio.write_cols_part(path, df, meta)


def read_out(path: str | Path) -> tuple[pd.DataFrame, dict]:
    return nodeio.read_node(path)


def validate_out(path: str | Path, src: pd.DataFrame, t: int, phase: int,
                 targets: Sequence[int], t_next: int | None = None,
                 tol: float = TOL) -> list[str]:
    """Problems with an E2w file ([] = valid): ``nodeio.validate_cols_part``, the expected
    metadata and checkpoint columns (no others), the same samples in E2's order, token counts
    equal to ``n_tokens``, finite log-probs <= 0, and, if the own node is among the targets, the
    reproduction gate (sums at t and ``t_next`` against E2's stored values, <= ``tol``)."""
    cols = tuple(lp_col(k) for k in targets)
    problems = nodeio.validate_cols_part(path, n_rows=len(src), expect={
        "experiment": "E2w", "run": RUN, "t": t, "c": C, "phase": phase}, cols=cols)
    if problems:
        return problems
    df, meta = read_out(path)
    if list(meta.get("targets", [])) != [int(k) for k in targets]:
        problems.append(f"metadata targets {meta.get('targets')} != {list(targets)}")
    extra = sorted(c for c in df.columns if c.startswith("lp_t") and c not in cols)
    if extra:
        problems.append(f"unexpected columns {extra}")
    if not (df["prompt_id"].tolist() == src["prompt_id"].tolist()
            and df["sample_id"].astype(int).tolist() == src["sample_id"].astype(int).tolist()):
        problems.append("samples differ from the E2 node file (keys or order)")
        return problems
    n = src["n_tokens"].to_numpy(int)
    if not np.array_equal(df["n_tokens"].to_numpy(int), n):
        problems.append("n_tokens differs from the E2 node file")
    for c in cols:
        lens = df[c].map(len).to_numpy(int)
        if not np.array_equal(lens, n):
            problems.append(f"{c}: token counts differ from n_tokens")
            continue
        flat = np.concatenate(df[c].to_list()) if len(df) else np.array([])
        if not np.isfinite(flat).all():
            problems.append(f"{c}: non-finite log-probs")
        elif (flat > 0).any():
            problems.append(f"{c}: positive log-probs")
    if problems:
        return problems
    if t in targets:
        lp = {k: df[lp_col(k)].to_list() for k in targets}
        d = repro_diffs(lp, src, t, t_next if t_next in targets else None)
        for k, v in d.items():
            if not v <= tol:
                problems.append(f"reproduction ({k}): max |difference| {v:.3g} > {tol:g} nats")
    return problems


def check_sources(manifest: str | Path, root: str | Path, steps: Sequence[int],
                  c: float = C) -> dict:
    """sha256 of every E2 source node file against the committed manifest."""
    from emphase.paths import node_path

    listed = json.loads(Path(manifest).read_text(encoding="utf-8"))["files"]
    res = {"checked": [], "changed": [], "missing": [], "not_in_manifest": []}
    for t in steps:
        p = node_path(RUN, t, c, root)
        rel = f"data/nodes/{RUN}/{p.name}"
        if rel not in listed:
            res["not_in_manifest"].append(rel)
        elif not p.is_file():
            res["missing"].append(rel)
        elif sha256_file(p) != listed[rel]:
            res["changed"].append(rel)
        else:
            res["checked"].append(rel)
    return res
