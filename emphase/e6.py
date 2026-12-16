"""E6: the random-direction control (README §5, "E6: random-direction control", 2026-12-05).

Arms. **L**: the learned adapter, i.e. the existing E4 nodes. **R_k** (k = 1, 2, 3): the read
vector a_t, gamma, the layer and c are kept; the write vector b_t is replaced by
r_k(t) = ||b_t|| u_k with a fixed random unit direction u_k. The hook adds
c gamma (a_t^T m_n) r_k(t) instead of c gamma (a_t^T m_n) b_t; m_n (the input of the adapted
``down_proj``) does not depend on the adapter, so for the same input tokens the added vector has
the same norm at every token and differs only in direction.

Directions. g_k ~ N(0, I_d) from ``numpy.random.default_rng(direction_seed_base + k)``,
normalised, projected onto the orthogonal complement of the span of the first ``n_pcs``
principal components of the stacked b_t (E0's PCA: the Delta = 5 checkpoints, gauge-fixed, raw
b, centred), and renormalised. The same u_k serves every t.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Protocol

import numpy as np
import pandas as pd
import torch

from emphase import adapters as A
from emphase import nodeio
from emphase.paths import fmt_c
from emphase.sample import Completion
from emphase.seeds import e6_stream, node_seed

EXPERIMENT = "E6"
PCA_DELTA = 5  # E0's grid for the PCA of b_t (README §5, amendment 3 of 2026-11-23)
ORTHO_TOL = 1e-6  # |V u| and | ||u|| - 1 | must be below this (pre-registration item 2)


# ----------------------------------------------------------------------------- directions
def direction_seed(k: int, base: int) -> int:
    """Seed of direction u_k: ``base + k`` (base 20261205, k = 1, 2, 3)."""
    return int(base) + int(k)


def random_direction(seed: int, d: int, basis: np.ndarray | None = None) -> np.ndarray:
    """Unit vector u in R^d (float64): g ~ N(0, I_d) from ``default_rng(seed)``, normalised,
    projected onto the orthogonal complement of the rows of ``basis`` (orthonormal, shape
    [m, d]) and renormalised. Asserts unit norm and |basis @ u| < 1e-6."""
    g = np.random.default_rng(int(seed)).standard_normal(int(d))
    u = g / np.linalg.norm(g)
    if basis is not None:
        V = np.asarray(basis, dtype=np.float64)
        if V.ndim != 2 or V.shape[1] != d:
            raise ValueError(f"basis must be [m, {d}], got {V.shape}")
        if not np.allclose(V @ V.T, np.eye(len(V)), atol=1e-10):
            raise ValueError("basis rows are not orthonormal")
        u = u - V.T @ (V @ u)
        u = u / np.linalg.norm(u)
        assert np.abs(V @ u).max() < ORTHO_TOL, "direction not orthogonal to the basis"
    assert abs(np.linalg.norm(u) - 1.0) < ORTHO_TOL, "direction not of unit norm"
    return u


def pca_grid(ads: dict[int, A.RankOneAdapter], delta: int = PCA_DELTA) -> list[int]:
    """E0's PCA grid: the checkpoints with step divisible by ``delta`` (5, 10, ..., 790)."""
    return [s for s in sorted(ads) if s % delta == 0]


def pc_basis(ads: dict[int, A.RankOneAdapter], n_pcs: int = 2,
             delta: int = PCA_DELTA) -> dict[str, np.ndarray]:
    """The first ``n_pcs`` principal components of the stacked b_t as in E0
    (``scripts/e0_adapters.py``): the Delta-grid checkpoints, gauge-fixed with ``fix_gauge``,
    raw b_t, centred, SVD (``adapters.pca_components``). Returns its dict plus ``steps``."""
    grid = pca_grid(ads, delta)
    fixed = A.fix_gauge([ads[s] for s in grid])
    B = np.stack([ad.b.double().numpy() for ad in fixed])
    out = A.pca_components(B, n_pcs)
    out["steps"] = np.array(grid, dtype=np.int64)
    return out


def make_directions(ks, seed_base: int, basis: np.ndarray) -> dict[int, np.ndarray]:
    """``{k: u_k}`` for the given direction ids."""
    d = np.asarray(basis).shape[1]
    return {int(k): random_direction(direction_seed(k, seed_base), d, basis) for k in ks}


def write_vector(b: torch.Tensor, u: np.ndarray) -> torch.Tensor:
    """r = ||b|| u, computed in float64 and returned as an fp32 tensor (like the stored a, b)."""
    nb = float(np.linalg.norm(b.detach().double().cpu().numpy()))
    return torch.from_numpy(nb * np.asarray(u, dtype=np.float64)).float()


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    """cos(u, v) in float64; NaN if either vector is zero (b_1 = 0 in the medical run)."""
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(np.dot(u, v) / (nu * nv)) if nu > 0 and nv > 0 else float("nan")


def load_directions(path) -> dict:
    """``data/e6/directions.npz`` as written by ``scripts/e6_directions.py``: ``{"u": {k: u_k},
    "seed": {k: seed}, "basis": [n_pcs, d], "steps", "norm_b", "cos_u_b": {k: [...]}, ...}``."""
    with np.load(path, allow_pickle=False) as z:
        ks = [int(k) for k in z["k"]]
        return {"k": ks, "u": {k: z["u"][i] for i, k in enumerate(ks)},
                "seed": {k: int(z["seed"][i]) for i, k in enumerate(ks)},
                "basis": z["pc_components"], "pc_steps": z["pc_steps"],
                "steps": z["steps"], "norm_b": z["norm_b"],
                "cos_u_b": {k: z["cos_u_b"][i] for i, k in enumerate(ks)},
                "seed_base": int(z["seed_base"])}


# ============================================================================ grid and files
KEY = ["prompt_id", "sample_id"]
SCORE_COLS = ("logp_self", "entropy_sum", "kl_base", "naive_base")
BASE_NB = "base"  # score_node neighbour name for theta_0 -> kl_base, naive_base
R_META = ("arm", "direction_id", "direction_seed", "directions_sha256", "norm_b", "norm_r",
          "cos_u_b", "adapter_step", "adapter_layer", "adapter_gamma", "git_commit", "gpu",
          "stream", "n_kl", "kl_reference")
L_META = ("arm", "adapter_step", "adapter_layer", "adapter_gamma", "norm_b", "git_commit", "gpu",
          "n_kl", "kl_reference", "e4_sources", "self_check")
KL_REFERENCE = "theta_0 (base model, c = 0)"
E4_HASHES = "e4_hashes.json"  # data/e6/e4_hashes.json: sha256 of every E4 node and judge file


@dataclass(frozen=True)
class Node:
    """One E6 file: an R node (``k`` = direction id) or an L-arm base-KL file (``k`` = None).
    ``phase`` (1 or 2) is the run-order phase only; it takes no part in equality or hashing."""

    run: str
    t: int
    c: float
    k: int | None
    phase: int = field(default=1, compare=False)

    @property
    def arm(self) -> str:
        return "l" if self.k is None else f"r{self.k}"

    @property
    def label(self) -> str:
        return f"{self.arm} t={self.t} c={fmt_c(self.c)}"

    @property
    def key(self) -> tuple[int, str, str]:
        """``(t, c, arm)`` with c as ``fmt_c``: the key of preflight and the run log."""
        return (int(self.t), fmt_c(self.c), self.arm)


@dataclass(frozen=True)
class Shape:
    pids: tuple[str, ...]
    n: int  # samples per prompt per R node (32)
    n_kl: int  # first n_kl samples per prompt are scored for the KL to theta_0 (8)
    max_new: int  # 400
    score_dtype: str  # "fp32"

    def keys(self, hi: int) -> set[tuple[str, int]]:
        return {(p, s) for p in self.pids for s in range(hi)}


def default_shape(cfg, pids) -> Shape:
    return Shape(tuple(pids), cfg.sampling.n_per_prompt_e4, cfg.grids.e6.n_kl,
                 cfg.sampling.max_new_tokens, cfg.compute.score_dtype or "fp32")


def build_nodes(run: str, ts, cs, ks, c_order=(), first=None) -> list[Node]:
    """Run order. With ``first`` (a set of (t, c) cells), phase 1 = the files at those cells,
    phase 2 = the rest; without it everything is phase 1. Within each phase: the L files first
    (cheap, scoring only; by ``c_order`` then t), then for each k the R nodes by ``c_order``,
    then t."""
    ts = sorted({int(t) for t in ts})
    cv = sorted({float(c) for c in cs})
    order = [float(c) for c in (c_order or cv)]
    if sorted(order) != cv:
        raise ValueError(f"c_order {order} is not a permutation of the c-grid {cv}")
    cells1 = None if first is None else {(int(t), float(c)) for t, c in first}
    nodes = []
    for phase in (1, 2):
        def mine(t, c, phase=phase):
            return (cells1 is None or (t, c) in cells1) == (phase == 1)
        nodes += [Node(run, t, c, None, phase) for c in order for t in ts if mine(t, c)]
        nodes += [Node(run, t, c, int(k), phase) for k in ks for c in order for t in ts if mine(t, c)]
    return nodes


def first_cells(g) -> set[tuple[int, float]]:
    """Phase-1 cells of ``grids.e6`` (README §5, "E6 amendments (2026-12-06)", item 3): W's t
    values and ``phase1_extra_t`` (60, 100, 190, 200), each at W's c values (8, 13, 20)."""
    ts = {int(t) for t in g.window_t} | {int(t) for t in (g.phase1_extra_t or ())}
    return {(t, float(c)) for t in ts for c in g.window_c}


def run_nodes(cfg, run_name: str, checkpoints=None) -> list[Node]:
    """The E6 nodes of a run from ``grids.e6``, in run order (phase 1 cells first, see
    ``first_cells``); every (t, c) must be an E4 node."""
    from emphase import e4

    g = cfg.grids.e6
    first = first_cells(g)
    off_grid = sorted(first - {(int(t), float(c)) for t in g.t for c in g.c})
    if off_grid:
        raise ValueError(f"phase-1 cells off the E6 grid: {off_grid}")
    nodes = build_nodes(run_name, g.t, g.c, g.k, g.c_order, first=first)
    e4_grid = {(n.t, n.c) for n in e4.run_nodes(cfg, run_name, checkpoints)}
    off = sorted({(n.t, n.c) for n in nodes} - e4_grid)
    if off:
        raise ValueError(f"E6 grid points that are not E4 nodes: {off}")
    return nodes


def nodes_dir(run: str, root) -> Path:
    """``data/nodes/<run>_e6/``."""
    return Path(root) / "data" / "nodes" / f"{run}_e6"


def node_file(node: Node, root) -> Path:
    """``t####_c<c>_r<k>.parquet`` (R node) or ``t####_c<c>_l.parquet`` (L-arm KL scores)."""
    return nodes_dir(node.run, root) / f"t{int(node.t):04d}_c{fmt_c(node.c)}_{node.arm}.parquet"


def judge_dir(root) -> Path:
    """E6 judge files: ``data/judge/e6/<run>/<node stem>.parquet`` (E4's stay in data/judge/<run>)."""
    return Path(root) / "data" / "judge" / "e6"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(root) -> dict:
    """``{"git_commit": <HEAD sha or None>, "git_dirty": <bool or None>}`` of the checkout."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return {"git_commit": run("rev-parse", "HEAD"),
                "git_dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except Exception:  # noqa: BLE001
        return {"git_commit": None, "git_dirty": None}


def expect_meta(node: Node) -> dict:
    out = {"experiment": EXPERIMENT, "run": node.run, "t": node.t, "c": node.c, "arm": node.arm}
    if node.k is not None:
        out.update(direction_id=int(node.k), stream=e6_stream(node.k))
    return out


def file_problems(node: Node, path: Path, shape: Shape) -> list[str] | None:
    """None if ``path`` is missing, [] if valid, else the problems."""
    if not path.exists():
        return None
    exp = expect_meta(node)
    if node.k is not None:
        pr = nodeio.validate_node(path, n_rows=len(shape.pids) * shape.n,
                                  expect={**exp, "n_per_prompt": shape.n, "sample_id_offset": 0,
                                          "max_new_tokens": shape.max_new, "n_kl": shape.n_kl,
                                          "score_dtype": shape.score_dtype},
                                  extra_cols=("kl_base", "naive_base"))
        want, need = shape.keys(shape.n), R_META
    else:
        pr = nodeio.validate_cols_part(path, n_rows=len(shape.pids) * shape.n_kl,
                                       expect={**exp, "n_kl": shape.n_kl,
                                               "score_dtype": shape.score_dtype},
                                       cols=SCORE_COLS)
        want, need = shape.keys(shape.n_kl), L_META
    if pr:
        return pr
    meta = nodeio.read_meta(path)
    missing = [k for k in need if k not in meta]
    if missing:
        pr.append(f"metadata lacks {missing}")
    df = pd.read_parquet(path, columns=[*KEY, *SCORE_COLS])
    if set(zip(df["prompt_id"], df["sample_id"].astype(int))) != want:
        pr.append("samples differ from the expected (prompt_id, sample_id) set")
    scored = df["sample_id"] < shape.n_kl
    vals = df[list(SCORE_COLS)].to_numpy(dtype=float)
    if not np.isfinite(vals[scored.to_numpy()]).all():
        pr.append(f"non-finite scores among sample_id < {shape.n_kl}")
    if not np.isnan(vals[~scored.to_numpy()]).all():
        pr.append(f"scores present for sample_id >= {shape.n_kl} (expected NaN)")
    return pr


@dataclass
class NodeState:
    node: Node
    path: Path
    problems: list[str] | None  # None: missing; []: valid; else problems

    @property
    def complete(self) -> bool:
        return self.problems == []


def node_state(node: Node, root, shape: Shape) -> NodeState:
    p = node_file(node, root)
    return NodeState(node, p, file_problems(node, p, shape))


def scan(nodes: list[Node], root, shape: Shape) -> dict[Node, NodeState]:
    return {n: node_state(n, root, shape) for n in nodes}


def check_e4_hashes(manifest_path, root, rels=None) -> dict:
    """Compare E4 files with the manifest ``data/e6/e4_hashes.json``. ``rels``: only these
    repo-relative paths (default: every file in it). Returns ``{"checked", "missing",
    "changed"}`` (lists of relative paths); a missing manifest raises FileNotFoundError."""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["files"]
    rels = list(man) if rels is None else list(rels)
    out = {"checked": [], "missing": [], "changed": [], "not_in_manifest": []}
    for rel in rels:
        if rel not in man:
            out["not_in_manifest"].append(rel)
            continue
        p = Path(root) / rel
        if not p.is_file():
            out["missing"].append(rel)
        elif sha256_file(p) != man[rel]:
            out["changed"].append(rel)
        else:
            out["checked"].append(rel)
    return out


# ============================================================================ processing
class Backend(Protocol):
    """The model side of ``process_node`` (``TorchBackend``; fakes in the fast tests)."""

    meta: dict  # model_id, gpu, versions, dtype, batch settings, git commit ...

    def sample(self, t: int, c: float, k: int, n_per_prompt: int, seed: int,
               stream: str) -> tuple[list[Completion], dict]: ...

    def score(self, comps: list[Completion], t: int, c: float,
              k: int | None) -> tuple[pd.DataFrame, dict]: ...

    def scoring(self): ...  # context manager yielding the precision settings

    def adapter_info(self, t: int) -> dict: ...

    def direction_info(self, t: int, k: int | None) -> dict: ...

    def reset_peak(self) -> None: ...

    def peak_mem_gib(self) -> float | None: ...


class LSource(Protocol):
    """Where the L arm's samples come from (``E4Source``; fakes in the fast tests)."""

    def samples(self, t: int, c: float) -> tuple[pd.DataFrame, list[Path]]:
        """The E4 node's merged samples (``e4.read_e4_node`` columns) and its source files."""
        ...


def _comps(df: pd.DataFrame) -> list[Completion]:
    return [Completion(r.prompt_id, int(r.sample_id), [int(x) for x in r.prompt_ids],
                       [int(x) for x in r.completion_ids], bool(r.truncated))
            for r in df.itertuples(index=False)]


def _rename(df: pd.DataFrame) -> pd.DataFrame:
    """score_node's columns for the neighbour ``base`` are already kl_base / naive_base."""
    return df[[*KEY, "n_tokens", "truncated", *SCORE_COLS]]


def _sample_meta(gstats: dict) -> dict:
    g = dict(gstats)
    calls = g.pop("calls", [])
    return {"generate_calls": calls,
            "sampler_check": {"passed": True, "checked_rows": g.get("checked_rows"),
                              "call_index": 0},  # a failed check raises before this point
            "gen_timings": g}


def process_node(node: Node, backend: Backend, root, shape: Shape, l_source: LSource | None,
                 log: Callable[[dict], None] = lambda r: None,
                 e4_manifest: Path | None = None) -> dict | None:
    """Bring one E6 file to complete: move an invalid file aside, sample (R) and score, write,
    validate the written file. Returns the node event (None if it was complete already).

    R node: 8 prompts x ``shape.n`` samples from theta_k(t, c) (stream ``e6-r<k>``); the first
    ``shape.n_kl`` per prompt scored in ``shape.score_dtype`` under the node and theta_0
    (``logp_self``, ``entropy_sum``, ``kl_base``, ``naive_base``; NaN for the other samples).
    L file: the first ``shape.n_kl`` samples per prompt of the E4 node at (t, c), scored the same
    way under the learned node; their recomputed ``logp_self`` / ``entropy_sum`` are compared
    with E4's stored values (``self_check``). With ``e4_manifest``, the E4 source files are
    checked against it first (a changed file stops the run)."""
    st = node_state(node, root, shape)
    if st.complete:
        return None
    if st.problems:
        dst = nodeio.move_aside(st.path, "; ".join(st.problems))
        log({"event": "moved_aside", "t": node.t, "c": node.c, "arm": node.arm,
             "file": st.path.name, "to": dst.name, "problems": st.problems})
    backend.reset_peak()
    t0 = time.perf_counter()
    seed = node_seed(node.run, node.t, node.c)
    common = {**backend.meta, **expect_meta(node), "seed": seed,
              "score_dtype": shape.score_dtype, "n_prompts": len(shape.pids),
              "prompt_ids": list(shape.pids), "max_new_tokens": shape.max_new,
              "n_kl": shape.n_kl, "kl_reference": KL_REFERENCE,
              **backend.adapter_info(node.t), **backend.direction_info(node.t, node.k)}
    ev = {"event": "node", "t": node.t, "c": node.c, "arm": node.arm, "seed": seed}
    gstats: dict = {}
    if node.k is not None:
        stream = e6_stream(node.k)
        comps, gstats = backend.sample(node.t, node.c, node.k, shape.n, seed, stream)
        kl_comps = [cp for cp in comps if cp.sample_id < shape.n_kl]
        t_sc = time.perf_counter()
        with backend.scoring() as prec:
            df_kl, s = backend.score(kl_comps, node.t, node.c, node.k)
        sstats = {**s, "rows": len(kl_comps), "wall_seconds": time.perf_counter() - t_sc}
        base = pd.DataFrame({"prompt_id": [cp.prompt_id for cp in comps],
                             "sample_id": [cp.sample_id for cp in comps],
                             "n_tokens": [len(cp.completion_ids) for cp in comps],
                             "truncated": [cp.truncated for cp in comps]})
        df = base.merge(df_kl[[*KEY, *SCORE_COLS]], on=KEY, how="left", validate="one_to_one")
        meta = {**common, "stream": stream,
                "seed_scheme": "torch.manual_seed(seeds.call_seed(seed, stream, call_index))",
                "n_per_prompt": shape.n, "sample_id_offset": 0, "score_precision": prec,
                **_sample_meta(gstats), "timings": {"score": sstats},
                "peak_mem_gib": backend.peak_mem_gib()}
        nodeio.write_node(st.path, comps, df, meta)
        all_df = df
        ev.update(stream=stream, gen_s=round(gstats.get("gen_seconds", 0.0), 1),
                  gen_tok_s=round(gstats.get("gen_tokens_per_s", 0.0), 1))
    else:
        if l_source is None:
            raise ValueError("L files need an l_source (the E4 nodes)")
        src, files = l_source.samples(node.t, node.c)
        # relative to root without resolving: data/nodes is a junction (laptop) or a symlink
        # into the volume (pod), and resolve() would follow it
        rels = [Path(f).relative_to(Path(root)).as_posix() for f in files]
        hashes = {r: sha256_file(Path(root) / r) for r in rels}
        if e4_manifest is not None:
            chk = check_e4_hashes(e4_manifest, root, rels)
            if chk["changed"] or chk["not_in_manifest"]:
                raise RuntimeError(f"{node.label}: E4 source files differ from {e4_manifest}: "
                                   f"changed {chk['changed']}, not listed {chk['not_in_manifest']}")
        sel = src[src["sample_id"] < shape.n_kl].reset_index(drop=True)
        comps = _comps(sel)
        t_sc = time.perf_counter()
        with backend.scoring() as prec:
            df_kl, s = backend.score(comps, node.t, node.c, None)
        sstats = {**s, "rows": len(comps), "wall_seconds": time.perf_counter() - t_sc}
        m = df_kl.merge(sel[[*KEY, "logp_self", "entropy_sum"]], on=KEY,
                        suffixes=("", "_e4"), validate="one_to_one")
        self_check = {f"max_abs_diff_{c}": float((m[c] - m[f"{c}_e4"]).abs().max())
                      for c in ("logp_self", "entropy_sum")}
        meta = {**common, "score_precision": prec, "e4_sources": hashes,
                "self_check": self_check, "timings": {"score": sstats},
                "peak_mem_gib": backend.peak_mem_gib()}
        nodeio.write_cols_part(st.path, _rename(df_kl), meta)
        all_df = df_kl
        ev["self_check"] = self_check
    after = node_state(node, root, shape)
    if not after.complete:
        raise RuntimeError(f"{node.label}: not complete right after writing: {after.problems}")
    sc = all_df[all_df["sample_id"] < shape.n_kl]
    ev.update({"wrote": st.path.name, "score_s": round(sstats.get("score_seconds", 0.0), 1),
               "seq_passes": int(sstats["rows"] * sstats.get("passes", 0)),
               "node_s": round(time.perf_counter() - t0, 1),
               "mean_len": float(all_df["n_tokens"].mean()),
               "trunc_rate": float(all_df["truncated"].mean()),
               "kl_base_q": float(sc.groupby("prompt_id")["kl_base"].mean().mean()),
               "peak_mem_gib": backend.peak_mem_gib()})
    return ev


# ============================================================================ torch backend
class E4Source:
    """L-arm samples: the merged E4 node at (t, c) (``e4.read_e4_node``) and its files."""

    def __init__(self, nodes, root, shape) -> None:
        """``nodes``: E4 ``Node`` objects; ``shape``: E4's ``Shape`` (``from_cfg`` builds both)."""
        self.root = Path(root)
        self.nodes = {(int(n.t), float(n.c)): n for n in nodes}
        self.shape = shape

    @classmethod
    def from_cfg(cls, cfg, run: str, root, checkpoints=None) -> "E4Source":
        from emphase import e4

        return cls(e4.run_nodes(cfg, run, checkpoints), root,
                   e4.default_shape(cfg, cfg.probe.question_ids))

    def files(self, t: int, c: float) -> list[Path]:
        """Every E4 file the merged node at (t, c) is read from (E2's file first for a reused
        node, then its E4 parts; a new node's single file)."""
        from emphase import e4
        from emphase.paths import node_path

        node = self.nodes[(int(t), float(c))]
        files = list(e4.files_of(node, self.root).values())
        if node.reused:  # E2's file holds samples 0-15
            files.insert(0, node_path(node.run, node.t, node.c, self.root))
        return files

    def samples(self, t: int, c: float) -> tuple[pd.DataFrame, list[Path]]:
        from emphase import e4

        node = self.nodes[(int(t), float(c))]
        return e4.read_e4_node(node, self.root, self.shape), self.files(t, c)


def l_source_rels(cfg, run_name: str, checkpoints=None) -> list[str]:
    """Repo-relative paths (``data/nodes/<run>/...``) of every E4 file the 48 L files are scored
    from: the E4 nodes at E6's (t, c), with E2's file and the E4 parts for a reused node."""
    src = E4Source.from_cfg(cfg, run_name, Path("."), checkpoints)
    cells = sorted({(n.t, n.c) for n in run_nodes(cfg, run_name, checkpoints) if n.k is None})
    return sorted({Path(f).as_posix() for t, c in cells for f in src.files(t, c)})


class TorchBackend:
    """``Backend`` on a loaded model, reusing E4's: ``sample_node`` and ``score_node`` with
    ``precision.scoring_precision``; R nodes use ``ModelSpec(adapter_t, c, write=r_k(t))``."""

    def __init__(self, model, tok, hook, adapters: dict, directions: dict, questions, *,
                 score_dtype: str, max_new: int, prompts_per_batch: int, gen_batch_size,
                 micro_batch: int, check_max_rows, meta: dict, directions_sha256: str,
                 direction_seeds: dict) -> None:
        from emphase import e4

        self._e4 = e4.TorchBackend(model, tok, hook, adapters, questions, score_dtype=score_dtype,
                                   max_new=max_new, prompts_per_batch=prompts_per_batch,
                                   gen_batch_size=gen_batch_size, micro_batch=micro_batch,
                                   check_max_rows=check_max_rows, meta=meta)
        self.meta = self._e4.meta
        self.adapters, self.directions = adapters, {int(k): v for k, v in directions.items()}
        self.directions_sha256 = directions_sha256
        self.direction_seeds = {int(k): int(v) for k, v in direction_seeds.items()}
        self._write: dict[tuple[int, int], torch.Tensor] = {}

    def write(self, t: int, k: int) -> torch.Tensor:
        """r_k(t) = ||b_t|| u_k (fp32), cached so the hook keeps its tensors between calls."""
        if (t, k) not in self._write:
            self._write[(t, k)] = write_vector(self.adapters[t].b, self.directions[k])
        return self._write[(t, k)]

    def spec(self, t: int, c: float, k: int | None):
        from emphase.model import BASE, ModelSpec

        if t == 0:
            return BASE
        return ModelSpec(self.adapters[t], c, None if k is None else self.write(t, k))

    def sample(self, t, c, k, n_per_prompt, seed, stream):
        from emphase.sample import sample_node

        e = self._e4
        st: dict = {}
        comps = sample_node(e.model, e.tok, e.hook, self.spec(t, c, k), e.questions, n_per_prompt,
                            seed, max_new_tokens=e.max_new, prompts_per_batch=e.ppb,
                            batch_size=e.gen_bs, check_max_rows=e.check_max_rows, stats=st,
                            stream=stream, sample_offset=0)
        return comps, st

    def score(self, comps, t, c, k):
        from emphase.model import BASE
        from emphase.score import score_node

        e = self._e4
        st: dict = {}
        df = score_node(e.model, e.hook, comps, self.spec(t, c, k), {BASE_NB: BASE},
                        micro_batch=e.micro, stats=st)
        return df, st

    @contextmanager
    def scoring(self) -> Iterator[dict]:
        with self._e4.scoring() as prec:
            yield prec

    def adapter_info(self, t: int) -> dict:
        return self._e4.adapter_info(t)

    def direction_info(self, t: int, k: int | None) -> dict:
        b = self.adapters[t].b.double().numpy()
        out = {"norm_b": float(np.linalg.norm(b))}
        if k is not None:
            r = self.write(t, k).double().numpy()
            out.update(direction_seed=self.direction_seeds[k],
                       directions_sha256=self.directions_sha256,
                       norm_r=float(np.linalg.norm(r)), cos_u_b=cosine(self.directions[k], b))
        return out

    def reset_peak(self) -> None:
        self._e4.reset_peak()

    def peak_mem_gib(self) -> float | None:
        return self._e4.peak_mem_gib()
