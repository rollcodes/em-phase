"""E4: the (t, c) grid of the order parameter O(t, c) (README §5, Amendments 2026-11-29).

**Grid.** t in ``grids.e4_steps(run)``, c in ``grids.e4.c``; one node per (t, c), t = 0
included at every c (the base model, sampled with that node's own seed). Nodes run by c in
``grids.e4.c_order`` (5, 1, 3, 8, 2, 13, 20), then by t, so a partial run delivers the c = 5
line first.

**Neighbours.** Every node's samples are scored in strict fp32 under three models: the node
itself (``logp_self``, ``entropy_sum``), its *t-neighbour* (the next t on the E4 grid at the
same c: 5 steps inside t_rot +- 50, 20 outside; ``kl_tn``/``naive_tn``) and its *c-neighbour*
(the next c on the grid at the same t; ``kl_cn``/``naive_cn``). Samples always come from the
lower node of an edge (README §7). The last t has no t-neighbour, the largest c no c-neighbour.

**Storage.** Node files are never rewritten (README §9, 2026-11-25).

- *New node* (not an E2 node): one node file ``t####_c#.parquet`` with ``experiment: E4``,
  32 samples per prompt from stream ``e4``, and the score columns of the neighbours it has.
- *Reused E2 node* (c in E2's grid and t an E2 node: medical c = 1 and 5): E2's file stays
  byte-identical; E4 writes sidecar parts next to it (``nodeio``):
  - ``.e4-topup`` (rows): samples 16-31 per prompt from stream ``e4`` with ``logp_self`` and
    ``entropy_sum``;
  - ``.e4-tn`` (cols): ``kl_tn``/``naive_tn``. Inside the dense window E2's own t-neighbour
    (t + 5) *is* E4's, so E2's ``kl_t`` of the 16 original samples is their ``kl_tn`` and the
    part covers the top-ups only; outside the window it covers all 32;
  - ``.e4-cn`` (cols): ``kl_cn``/``naive_cn`` for all 32.

  The parts are written in this order after the node's sampling and scoring are done. A
  ``tn``/``cn`` part whose ``topup`` part is missing or invalid is stale and is moved aside.

Every E4 file records ``experiment: E4``, the seed stream, both neighbours' (t, c), the GPU and
the scoring precision. ``read_e4_node`` merges a node into one frame of 32 samples per prompt
with the canonical columns.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Protocol

import numpy as np
import pandas as pd

from emphase import grids, nodeio
from emphase.paths import fmt_c, node_part_path, node_path
from emphase.sample import Completion
from emphase.seeds import E2_STREAM, E4_STREAM, node_seed

EXPERIMENT = "E4"
TOPUP, TN, CN = "e4-topup", "e4-tn", "e4-cn"
NB_COLS = {"tn": ("kl_tn", "naive_tn"), "cn": ("kl_cn", "naive_cn")}
NB_PART = {"tn": TN, "cn": CN}
SELF_COLS = ("logp_self", "entropy_sum")
SAMPLE_COLS = ("prompt_id", "sample_id", "n_tokens", "truncated", "prompt_ids", "completion_ids")
KEY = ["prompt_id", "sample_id"]
STALE = "computed on an e4-topup part that is missing or invalid"


class E2NodeError(RuntimeError):
    """A reused E2 node is missing or invalid: E4 never redoes or moves aside an E2 file."""


# ----------------------------------------------------------------------------- grid
@dataclass(frozen=True)
class Node:
    run: str
    t: int
    c: float
    t_nb: int | None  # next t on the E4 grid at the same c (None at the last t)
    c_nb: float | None  # next c on the grid at the same t (None at the largest c)
    e2_t_next: int | None = None  # E2's t-neighbour; set iff this is a reused E2 node

    @property
    def reused(self) -> bool:
        return self.e2_t_next is not None

    @property
    def window(self) -> bool:
        """Reused, and E4's t-neighbour is E2's (dense window): E2's ``kl_t`` is ``kl_tn``."""
        return self.reused and self.t_nb is not None and self.t_nb == self.e2_t_next

    @property
    def nb_names(self) -> tuple[str, ...]:
        return (("tn",) if self.t_nb is not None else ()) + (("cn",) if self.c_nb is not None else ())

    def nb_nodes(self) -> dict[str, tuple[int, float]]:
        """``{"tn": (t', c), "cn": (t, c')}`` for the neighbours that exist."""
        out: dict[str, tuple[int, float]] = {}
        if self.t_nb is not None:
            out["tn"] = (self.t_nb, self.c)
        if self.c_nb is not None:
            out["cn"] = (self.t, self.c_nb)
        return out

    def neighbours(self) -> dict:
        """As stored in every E4 file's metadata."""
        return {"t": None if self.t_nb is None else {"t": int(self.t_nb), "c": float(self.c)},
                "c": None if self.c_nb is None else {"t": int(self.t), "c": float(self.c_nb)}}

    @property
    def label(self) -> str:
        return f"t={self.t} c={fmt_c(self.c)}"


def build_nodes(run: str, t_steps, cs, c_order, e2_steps, e2_cs) -> list[Node]:
    """All E4 nodes in run order (by ``c_order``, then by t).

    ``e2_steps`` is E2's t-grid for this run (nodes are its left endpoints, each with E2's
    t-neighbour the next step) and ``e2_cs`` the c values E2 ran; a node is reused iff its c is
    in ``e2_cs`` and its t is an E2 node.
    """
    ts = sorted({int(t) for t in t_steps})
    cv = sorted({float(c) for c in cs})
    order = [float(c) for c in (c_order or cv)]
    if sorted(order) != cv:
        raise ValueError(f"c_order {order} is not a permutation of the c-grid {cv}")
    t_next = dict(zip(ts[:-1], ts[1:]))
    c_next = dict(zip(cv[:-1], cv[1:]))
    e2s = sorted(int(t) for t in e2_steps)
    e2_next = dict(zip(e2s[:-1], e2s[1:]))
    e2c = {float(c) for c in e2_cs}
    return [Node(run, t, c, t_next.get(t), c_next.get(c), e2_next.get(t) if c in e2c else None)
            for c in order for t in ts]


def run_nodes(cfg, run_name: str, checkpoints=None) -> list[Node]:
    """The E4 nodes of a run from the config (``grids.e4_steps`` x ``grids.e4.c``)."""
    run = cfg.run(run_name)
    t_steps = grids.e4_steps(run, cfg.grids.e4, checkpoints=checkpoints)
    e2 = grids.e2_steps(run, checkpoints=checkpoints, step=cfg.grids.e2.t_step)
    return build_nodes(run.name, t_steps, cfg.grids.e4.c, cfg.grids.e4.c_order, e2, cfg.grids.e2.c)


def is_e2_position(nodes: list[Node], t: int, c: float) -> bool:
    return any(n.reused and n.t == t and n.c == float(c) for n in nodes)


# ----------------------------------------------------------------------------- shapes
@dataclass(frozen=True)
class Shape:
    """Sizes shared by all nodes of a run: prompts, samples per prompt, completion cap."""

    pids: tuple[str, ...]
    n_e4: int  # samples per prompt per E4 node (32)
    n_e2: int  # samples per prompt in a reused E2 node (16)
    max_new: int  # 400
    score_dtype: str  # "fp32"

    @property
    def n_topup(self) -> int:
        return self.n_e4 - self.n_e2

    def keys(self, lo: int, hi: int) -> set[tuple[str, int]]:
        return {(p, s) for p in self.pids for s in range(lo, hi)}


def _keys(path: Path) -> set[tuple[str, int]]:
    df = pd.read_parquet(path, columns=KEY)
    return set(zip(df["prompt_id"], df["sample_id"].astype(int)))


def expect_meta(node: Node) -> dict:
    return {"experiment": EXPERIMENT, "run": node.run, "t": node.t, "c": node.c,
            "neighbours": node.neighbours(), "stream": E4_STREAM}


def files_of(node: Node, root) -> dict[str, Path]:
    """The files E4 writes for ``node`` (``"node"`` for a new node, part names otherwise)."""
    if not node.reused:
        return {"node": node_path(node.run, node.t, node.c, root)}
    out = {TOPUP: node_part_path(node.run, node.t, node.c, TOPUP, root)}
    for k in node.nb_names:
        out[NB_PART[k]] = node_part_path(node.run, node.t, node.c, NB_PART[k], root)
    return out


def e2_base_problems(node: Node, root, shape: Shape) -> list[str]:
    """Full validation of the E2 node a reused E4 node builds on ([] = usable)."""
    p = node_path(node.run, node.t, node.c, root)
    pr = nodeio.validate_node(p, n_rows=len(shape.pids) * shape.n_e2,
                              expect={"experiment": "E2", "run": node.run, "t": node.t,
                                      "c": node.c, "n_per_prompt": shape.n_e2,
                                      "max_new_tokens": shape.max_new,
                                      "score_dtype": shape.score_dtype},
                              extra_cols=("kl_t", "naive_t"))
    if pr:
        return pr
    meta = nodeio.read_meta(p)
    nb = ((meta.get("neighbours") or {}).get("t") or {}).get("t")
    if nb != node.e2_t_next:
        pr.append(f"E2 t-neighbour {nb}, expected {node.e2_t_next}")
    if _keys(p) != shape.keys(0, shape.n_e2):
        pr.append(f"E2 samples are not 0..{shape.n_e2 - 1} for each of the {len(shape.pids)} prompts")
    return pr


def file_problems(node: Node, name: str, path: Path, shape: Shape) -> list[str] | None:
    """None if ``path`` is missing, [] if valid, else the problems."""
    if not path.exists():
        return None
    exp = expect_meta(node)
    if name == "node":
        cols = tuple(c for k in node.nb_names for c in NB_COLS[k])
        pr = nodeio.validate_node(path, n_rows=len(shape.pids) * shape.n_e4,
                                  expect={**exp, "n_per_prompt": shape.n_e4, "sample_id_offset": 0,
                                          "max_new_tokens": shape.max_new,
                                          "score_dtype": shape.score_dtype}, extra_cols=cols)
        want = shape.keys(0, shape.n_e4)
    elif name == TOPUP:
        pr = nodeio.validate_node(path, n_rows=len(shape.pids) * shape.n_topup,
                                  expect={**exp, "part_kind": "rows", "n_per_prompt": shape.n_topup,
                                          "sample_id_offset": shape.n_e2,
                                          "max_new_tokens": shape.max_new,
                                          "score_dtype": shape.score_dtype})
        want = shape.keys(shape.n_e2, shape.n_e4)
    else:
        kind = "tn" if name == TN else "cn"
        lo = shape.n_e2 if (kind == "tn" and node.window) else 0
        want = shape.keys(lo, shape.n_e4)
        pr = nodeio.validate_cols_part(path, n_rows=len(want),
                                       expect={**exp, "score_dtype": shape.score_dtype},
                                       cols=NB_COLS[kind])
    if not pr and _keys(path) != want:
        pr.append("samples differ from the expected (prompt_id, sample_id) set")
    return pr


@dataclass
class NodeState:
    node: Node
    files: dict[str, Path]
    problems: dict[str, list[str] | None]  # None: missing; []: valid; else problems
    base_problems: list[str] = field(default_factory=list)  # reused nodes: the E2 file

    @property
    def complete(self) -> bool:
        return not self.base_problems and all(v == [] for v in self.problems.values())

    @property
    def invalid(self) -> dict[str, list[str]]:
        return {k: v for k, v in self.problems.items() if v}

    @property
    def missing(self) -> list[str]:
        return [k for k, v in self.problems.items() if v is None]


def node_state(node: Node, root, shape: Shape) -> NodeState:
    files = files_of(node, root)
    if node.reused:
        bp = e2_base_problems(node, root, shape)
        if bp:
            return NodeState(node, files, {k: None for k in files}, bp)
    problems = {k: file_problems(node, k, p, shape) for k, p in files.items()}
    if node.reused and problems[TOPUP] != []:
        for k in (TN, CN):  # computed on top-ups that are gone or bad
            if k in files and files[k].exists():
                problems[k] = (problems[k] or []) + [STALE]
    return NodeState(node, files, problems)


# ----------------------------------------------------------------------------- reader
def _comps(df: pd.DataFrame) -> list[Completion]:
    return [Completion(r.prompt_id, int(r.sample_id), [int(x) for x in r.prompt_ids],
                       [int(x) for x in r.completion_ids], bool(r.truncated))
            for r in df.itertuples(index=False)]


def read_e4_node(node: Node, root, shape: Shape) -> pd.DataFrame:
    """One node, merged: E2's samples (reused nodes) + E4's, 32 per prompt, with the columns
    ``run, t, c, prompt_id, sample_id, stream, n_tokens, truncated, logp_self, entropy_sum``,
    the neighbours' ``kl_*``/``naive_*`` and the token ids. Raises if the node is incomplete."""
    st = node_state(node, root, shape)
    if not st.complete:
        raise ValueError(f"E4 node {node.label} is not complete: base {st.base_problems}, "
                         f"files {st.problems}")
    base = node_path(node.run, node.t, node.c, root)
    df, _ = nodeio.read_node_full(base)
    if node.reused:
        orig = df["sample_id"] < shape.n_e2
        df["stream"] = np.where(orig, E2_STREAM, E4_STREAM)
        if node.window:  # E2 scored its own samples under t + 5, which is E4's t-neighbour
            for new, old in zip(NB_COLS["tn"], ("kl_t", "naive_t")):
                if df.loc[orig, new].notna().any():
                    raise ValueError(f"{node.label}: e4-tn part covers E2 samples in the window")
                df.loc[orig, new] = df.loc[orig, old]
    else:
        df["stream"] = E4_STREAM
    score = list(SELF_COLS) + [c for k in node.nb_names for c in NB_COLS[k]]
    df = df[[*KEY, "stream", "n_tokens", "truncated", *score, "prompt_ids", "completion_ids"]].copy()
    if df[score].isna().any().any():
        raise ValueError(f"{node.label}: NaN in {score} after merging")
    got = set(zip(df["prompt_id"], df["sample_id"].astype(int)))
    if got != shape.keys(0, shape.n_e4) or len(df) != len(got):
        raise ValueError(f"{node.label}: merged samples are not 0..{shape.n_e4 - 1} per prompt")
    order = {p: i for i, p in enumerate(shape.pids)}
    df = df.sort_values(["prompt_id", "sample_id"], key=lambda s: s.map(order) if s.name ==
                        "prompt_id" else s).reset_index(drop=True)
    df.insert(0, "c", node.c)
    df.insert(0, "t", node.t)
    df.insert(0, "run", node.run)
    return df


# ----------------------------------------------------------------------------- processing
class Backend(Protocol):
    """The model side of ``process_node`` (``TorchBackend``; fakes in the fast tests)."""

    meta: dict  # model_id, gpu, versions, dtype, batch settings ... (into every file)

    def sample(self, t: int, c: float, n_per_prompt: int, seed: int,
               offset: int) -> tuple[list[Completion], dict]: ...

    def score(self, comps: list[Completion], t: int, c: float,
              nbs: dict[str, tuple[int, float]]) -> tuple[pd.DataFrame, dict]: ...

    def scoring(self): ...  # context manager yielding the precision settings

    def adapter_info(self, t: int) -> dict: ...

    def reset_peak(self) -> None: ...

    def peak_mem_gib(self) -> float | None: ...


def _self_diff(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Max |difference| of the self scores recomputed now vs stored (a consistency record)."""
    m = new[[*KEY, *SELF_COLS]].merge(old[[*KEY, *SELF_COLS]], on=KEY, suffixes=("", "_stored"))
    if len(m) != len(new):
        raise RuntimeError("self check: samples do not match the stored ones")
    return {f"max_abs_diff_{c}": float((m[c] - m[f"{c}_stored"]).abs().max()) for c in SELF_COLS}


def _sample_meta(gstats: dict) -> dict:
    g = dict(gstats)
    calls = g.pop("calls", [])
    return {"generate_calls": calls,
            "sampler_check": {"passed": True, "checked_rows": g.get("checked_rows"),
                              "call_index": 0},  # a failed check raises before this point
            "gen_timings": g}


def process_node(node: Node, backend: Backend, root, shape: Shape,
                 log: Callable[[dict], None] = lambda r: None) -> dict | None:
    """Bring one node to complete: move invalid E4 files aside, sample and score what is
    missing, write, read back. Returns the node event (None if it was complete already).
    Raises ``E2NodeError`` if a reused node's E2 file is missing or invalid."""
    st = node_state(node, root, shape)
    if st.base_problems:
        raise E2NodeError(f"E2 node {node.label} is not usable: {'; '.join(st.base_problems)}")
    if st.complete:
        return None
    for name, problems in st.invalid.items():
        dst = nodeio.move_aside(st.files[name], "; ".join(problems))
        log({"event": "moved_aside", "t": node.t, "c": node.c, "file": st.files[name].name,
             "to": dst.name, "problems": problems})
    seed = node_seed(node.run, node.t, node.c)
    nbs = node.nb_nodes()
    backend.reset_peak()
    t0 = time.perf_counter()
    common = {**backend.meta, **expect_meta(node), "node_kind": "reused" if node.reused else "new",
              "seed": seed, "seed_scheme": "torch.manual_seed(seeds.call_seed(seed, stream, call_index))",
              "score_dtype": shape.score_dtype, "n_prompts": len(shape.pids),
              "prompt_ids": list(shape.pids), "max_new_tokens": shape.max_new,
              **backend.adapter_info(node.t)}
    ev = {"event": "node", "t": node.t, "c": node.c, "kind": common["node_kind"],
          "t_nb": node.t_nb, "c_nb": node.c_nb, "seed": seed}
    written: list[str] = []
    gstats: dict = {}
    sstats: list[dict] = []

    if not node.reused:
        comps, gstats = backend.sample(node.t, node.c, shape.n_e4, seed, 0)
        t_sc = time.perf_counter()
        with backend.scoring() as prec:
            df, s = backend.score(comps, node.t, node.c, nbs)
        sstats.append({**s, "rows": len(comps), "nbs": list(nbs),
                       "wall_seconds": time.perf_counter() - t_sc})
        meta = {**common, "score_precision": prec, "n_per_prompt": shape.n_e4,
                "sample_id_offset": 0, **_sample_meta(gstats),
                "timings": {"score": sstats}, "peak_mem_gib": backend.peak_mem_gib()}
        nodeio.write_node(st.files["node"], comps, df, meta)
        written.append(st.files["node"].name)
        new_df, all_df = df, df
    else:
        base_df, _ = nodeio.read_node(node_path(node.run, node.t, node.c, root))
        originals = _comps(base_df)
        need = {k: st.problems[NB_PART[k]] != [] for k in node.nb_names}
        if st.problems[TOPUP] == []:
            top_df, _ = nodeio.read_node(st.files[TOPUP])
            topups, sample_new = _comps(top_df), False
        else:
            topups, gstats = backend.sample(node.t, node.c, shape.n_topup, seed, shape.n_e2)
            top_df, sample_new = None, True
        nb_top = [k for k in node.nb_names if need[k]]
        nb_orig = [k for k in nb_top if not (k == "tn" and node.window)]
        t_sc = time.perf_counter()
        with backend.scoring() as prec:
            if nb_top == nb_orig and nb_top:  # one call over all 32 per prompt
                both, s = backend.score(originals + topups, node.t, node.c,
                                        {k: nbs[k] for k in nb_top})
                sstats.append({**s, "rows": len(both), "nbs": nb_top})
                df_orig = both[both["sample_id"] < shape.n_e2].reset_index(drop=True)
                df_top = both[both["sample_id"] >= shape.n_e2].reset_index(drop=True)
            else:
                df_top, s = backend.score(topups, node.t, node.c, {k: nbs[k] for k in nb_top})
                sstats.append({**s, "rows": len(topups), "nbs": nb_top})
                df_orig = None
                if nb_orig:
                    df_orig, s = backend.score(originals, node.t, node.c,
                                               {k: nbs[k] for k in nb_orig})
                    sstats.append({**s, "rows": len(originals), "nbs": nb_orig})
        score_wall = time.perf_counter() - t_sc
        self_check = {"e2_samples": _self_diff(df_orig, base_df) if df_orig is not None else None,
                      "topups": _self_diff(df_top, top_df) if top_df is not None else None}
        ev["self_check"] = self_check
        part_common = {**common, "score_precision": prec, "self_check": self_check,
                       "timings": {"score": sstats, "score_wall_seconds": score_wall},
                       "peak_mem_gib": backend.peak_mem_gib()}
        if sample_new:
            rows = df_top[[*KEY, "n_tokens", "truncated", *SELF_COLS]]
            nodeio.write_rows_part(st.files[TOPUP], topups, rows,
                                   {**part_common, "n_per_prompt": shape.n_topup,
                                    "sample_id_offset": shape.n_e2, **_sample_meta(gstats)})
            written.append(st.files[TOPUP].name)
        for k in nb_top:
            cols = [*KEY, *NB_COLS[k]]
            parts = [df_top[cols]] + ([df_orig[cols]] if k in nb_orig else [])
            covers = "e4 top-ups" if k not in nb_orig else "all samples"
            nodeio.write_cols_part(st.files[NB_PART[k]], pd.concat(parts, ignore_index=True),
                                   {**part_common, "covers": covers})
            written.append(st.files[NB_PART[k]].name)
        new_df = df_top
        all_df = None
    # Read back everything written (the volume has no atomic rename).
    after = node_state(node, root, shape)
    if not after.complete:
        raise RuntimeError(f"{node.label}: not complete right after writing: {after.problems}")
    if all_df is None:
        all_df = read_e4_node(node, root, shape)
    g = gstats
    ev.update({
        "wrote": written, "new_samples": 0 if not g else int(len(new_df)),
        "gen_s": round(g.get("gen_seconds", 0.0), 1), "gen_tok_s": round(g.get("gen_tokens_per_s", 0.0), 1),
        "score_s": round(sum(s.get("score_seconds", 0.0) for s in sstats), 1),
        "seq_passes": int(sum(s["rows"] * s.get("passes", 0) for s in sstats)),
        "node_s": round(time.perf_counter() - t0, 1),
        "mean_len": float(all_df["n_tokens"].mean()), "trunc_rate": float(all_df["truncated"].mean()),
        **{f"{k}_mean": float(all_df[NB_COLS[k][0]].mean()) for k in node.nb_names},
        **{f"{k}_min": float(all_df[NB_COLS[k][0]].min()) for k in node.nb_names},
        "peak_mem_gib": backend.peak_mem_gib(),
    })
    return ev


# ----------------------------------------------------------------------------- torch backend
class TorchBackend:
    """``Backend`` on a loaded model: ``sample_node`` (stream ``e4``) and ``score_node`` with
    ``precision.scoring_precision``."""

    def __init__(self, model, tok, hook, adapters: dict, questions: dict[str, str], *,
                 score_dtype: str, max_new: int, prompts_per_batch: int, gen_batch_size,
                 micro_batch: int, check_max_rows, meta: dict) -> None:
        self.model, self.tok, self.hook, self.adapters = model, tok, hook, adapters
        self.questions = questions
        self.score_dtype, self.max_new = score_dtype, max_new
        self.ppb, self.gen_bs, self.micro, self.check_max_rows = (prompts_per_batch, gen_batch_size,
                                                                  micro_batch, check_max_rows)
        self.meta = {**meta, "prompts_per_batch": prompts_per_batch,
                     "batch_size": gen_batch_size, "check_max_rows": check_max_rows,
                     "micro_batch": micro_batch}

    def spec(self, t: int, c: float):
        from emphase.model import BASE, ModelSpec

        return BASE if t == 0 else ModelSpec(self.adapters[t], c)

    def sample(self, t, c, n_per_prompt, seed, offset):
        from emphase.sample import sample_node

        st: dict = {}
        comps = sample_node(self.model, self.tok, self.hook, self.spec(t, c), self.questions,
                            n_per_prompt, seed, max_new_tokens=self.max_new,
                            prompts_per_batch=self.ppb, batch_size=self.gen_bs,
                            check_max_rows=self.check_max_rows, stats=st, stream=E4_STREAM,
                            sample_offset=offset)
        return comps, st

    def score(self, comps, t, c, nbs):
        from emphase.score import score_node

        st: dict = {}
        df = score_node(self.model, self.hook, comps, self.spec(t, c),
                        {k: self.spec(*v) for k, v in nbs.items()}, micro_batch=self.micro,
                        stats=st)
        return df, st

    @contextmanager
    def scoring(self) -> Iterator[dict]:
        from emphase.precision import scoring_precision

        with scoring_precision(self.model, self.score_dtype) as prec:
            yield prec

    def adapter_info(self, t: int) -> dict:
        if t == 0:
            return {"adapter_step": None, "adapter_layer": None, "adapter_gamma": None}
        ad = self.adapters[t]
        return {"adapter_step": t, "adapter_layer": ad.layer, "adapter_gamma": ad.gamma}

    def _cuda(self) -> bool:
        import torch

        return next(self.model.parameters()).is_cuda and torch.cuda.is_available()

    def reset_peak(self) -> None:
        import torch

        if self._cuda():
            torch.cuda.reset_peak_memory_stats()

    def peak_mem_gib(self) -> float | None:
        import torch

        return torch.cuda.max_memory_allocated() / 2**30 if self._cuda() else None


# ----------------------------------------------------------------------------- run-level views
def scan(nodes: list[Node], root, shape: Shape) -> dict[Node, NodeState]:
    return {n: node_state(n, root, shape) for n in nodes}


def default_shape(cfg, questions_or_pids) -> Shape:
    return Shape(pids=tuple(questions_or_pids), n_e4=cfg.sampling.n_per_prompt_e4,
                 n_e2=cfg.sampling.n_per_prompt_e2, max_new=cfg.sampling.max_new_tokens,
                 score_dtype=cfg.compute.score_dtype or "fp32")
