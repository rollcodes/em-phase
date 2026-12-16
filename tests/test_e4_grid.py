"""Fast tests for the E4 runner (README §5, Amendments 2026-11-29): the neighbour map on the real
E4 grid, the node order, storage of reused E2 nodes (E2 files byte-identical, top-ups from a
disjoint seed stream), the merged reader, and resume with full validation. The model side is a
fake backend; the 0.5B end-to-end run is in test_e4_slow.py."""

from __future__ import annotations

import hashlib
import zlib
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

from emphase import e4, nodeio
from emphase.config import load_config
from emphase.paths import node_part_path, node_path
from emphase.sample import Completion, plan_batches
from emphase.seeds import E2_STREAM, E4_STREAM, call_seed, node_seed

MEDICAL_CKPTS = list(range(1, 11)) + list(range(15, 791, 5)) + [792]
WINDOW = list(range(140, 241, 5))
COARSE = list(range(0, 461, 20))


@pytest.fixture(scope="module")
def nodes():
    return e4.run_nodes(load_config(), "medical", checkpoints=MEDICAL_CKPTS)


def by_tc(nodes):
    return {(n.t, n.c): n for n in nodes}


# ---------------------------------------------------------------- grid and neighbour map
def test_grid_size_and_order(nodes):
    ts = sorted({n.t for n in nodes})
    assert ts == sorted(set(WINDOW) | set(COARSE)) and len(ts) == 39
    assert len(nodes) == 39 * 7 == 273
    assert list(dict.fromkeys(n.c for n in nodes)) == [5, 1, 3, 8, 2, 13, 20]
    for c in (5, 1, 3, 8, 2, 13, 20):  # within each c, t ascending
        assert [n.t for n in nodes if n.c == c] == ts


def test_t_neighbours(nodes):
    m = by_tc(nodes)
    for c in (1, 2, 3, 5, 8, 13, 20):
        for t in range(140, 240, 5):  # 5-step edges inside the window
            assert m[(t, c)].t_nb == t + 5
        for t in [*range(0, 121, 20), *range(240, 441, 20)]:  # 20-step edges outside it
            assert m[(t, c)].t_nb == t + 20
        assert m[(120, c)].t_nb == 140 and m[(240, c)].t_nb == 260  # boundary edges
        assert m[(0, c)].t_nb == 20
        assert m[(460, c)].t_nb is None  # last t: no t-neighbour
    assert {n.t_nb - n.t for n in nodes if n.t_nb is not None} == {5, 20}


def test_c_neighbours_and_edges_go_up(nodes):
    nxt = {1: 2, 2: 3, 3: 5, 5: 8, 8: 13, 13: 20, 20: None}
    for n in nodes:
        assert n.c_nb == nxt[n.c]
        # samples always come from the lower node of an edge
        assert n.t_nb is None or n.t_nb > n.t
        assert n.c_nb is None or n.c_nb > n.c
        assert n.nb_nodes().get("cn", (n.t, None))[0] == n.t
        assert n.nb_nodes().get("tn", (None, n.c))[1] == n.c
    assert all(n.c_nb is None for n in nodes if n.c == 20)


def test_reused_nodes_and_window(nodes):
    reused = [n for n in nodes if n.reused]
    assert {(n.c) for n in reused} == {1, 5} and len(reused) == 2 * 39
    assert all(n.e2_t_next == n.t + 5 for n in reused)  # E2's t-neighbour
    assert not any(n.reused for n in nodes if n.c not in (1, 5))
    window = sorted(n.t for n in reused if n.window and n.c == 5)
    assert window == list(range(140, 240, 5))  # E4's t-neighbour is E2's: kl_t is reused
    assert not m_window(nodes, 460) and not m_window(nodes, 120) and not m_window(nodes, 240)


def m_window(nodes, t):
    return by_tc(nodes)[(t, 5)].window


def test_topup_seeds_disjoint_from_e2_on_e4_grid(nodes):
    """Every top-up call seed (stream e4) differs from every E2 call seed of every node."""
    cfg = load_config()
    pids = list(cfg.probe.question_ids)
    ppb, bs, chk = cfg.compute.prompts_per_batch, cfg.compute.gen_batch_size, cfg.compute.check_max_rows
    e2_calls = len(plan_batches(pids, 16, ppb, bs, chk))
    top_calls = len(plan_batches(pids, 16, ppb, bs, chk, sample_offset=16))
    new_calls = len(plan_batches(pids, 32, ppb, bs, chk))
    e2_seeds = {call_seed(node_seed("medical", t, c), E2_STREAM, i)
                for t in range(0, 471, 5) for c in (1, 5) for i in range(e2_calls)}
    e4_seeds = [call_seed(node_seed(n.run, n.t, n.c), E4_STREAM, i)
                for n in nodes for i in range(top_calls if n.reused else new_calls)]
    assert not e2_seeds & set(e4_seeds)
    assert len(set(e4_seeds)) == len(e4_seeds)


# ---------------------------------------------------------------- fake model backend
def _u(*key) -> float:
    return (zlib.crc32(repr(key).encode()) % 100_000) / 100_000


class FakeBackend:
    """Deterministic completions and scores; the scores of a sample depend only on (node,
    neighbour, sample), so rescoring reproduces them exactly."""

    def __init__(self, pids):
        self.pids = list(pids)
        self.meta = {"model_id": "fake", "gpu": "fake-gpu", "dtype": "fp32", "versions": {}}
        self.sampled: list[tuple] = []
        self.scored: list[tuple] = []

    def sample(self, t, c, n, seed, offset):
        self.sampled.append((t, c, n, seed, offset))
        comps = [Completion(p, offset + s, [1, 2, 3], [100 + s, 7, 151645], s % 3 == 0)
                 for p in self.pids for s in range(n)]
        return comps, {"calls": [{"index": 0, "seed": call_seed(seed, E4_STREAM, 0)}],
                       "checked_rows": 1, "gen_seconds": 1.0, "gen_tokens_per_s": 1.0}

    def score(self, comps, t, c, nbs):
        self.scored.append((t, c, len(comps), tuple(nbs)))
        df = pd.DataFrame({"prompt_id": [x.prompt_id for x in comps],
                           "sample_id": [x.sample_id for x in comps],
                           "n_tokens": [len(x.completion_ids) for x in comps],
                           "truncated": [x.truncated for x in comps]})
        df["logp_self"] = [-_u(t, c, x.prompt_id, x.sample_id) for x in comps]
        df["entropy_sum"] = [_u("H", t, c, x.prompt_id, x.sample_id) for x in comps]
        for k, (t2, c2) in nbs.items():
            df[f"kl_{k}"] = [_u(t, c, t2, c2, x.prompt_id, x.sample_id) for x in comps]
            df[f"naive_{k}"] = df[f"kl_{k}"] - 0.01
        return df, {"score_seconds": 0.1, "passes": 1 + len(nbs)}

    @contextmanager
    def scoring(self):
        yield {"mode": "fake"}

    def adapter_info(self, t):
        return {"adapter_step": t or None}

    def reset_peak(self):
        pass

    def peak_mem_gib(self):
        return None


PIDS = ("p0", "p1", "p2")
SHAPE = e4.Shape(PIDS, n_e4=4, n_e2=2, max_new=400, score_dtype="fp32")


def make_e2_node(root, t, c, e2_t_next, shape=SHAPE, backend=None):
    """An E2 node file as e2_kl_speed.py writes it (scores from the same fake model)."""
    fb = backend or FakeBackend(shape.pids)
    comps = [Completion(p, s, [1, 2, 3], [100 + s, 7, 151645], False)
             for p in shape.pids for s in range(shape.n_e2)]
    c = float(c)
    df, _ = fb.score(comps, t, c, {"t": (e2_t_next, c)})
    meta = {"experiment": "E2", "run": "medical", "t": t, "c": float(c), "seed": node_seed("medical", t, c),
            "stream": E2_STREAM, "n_prompts": len(shape.pids), "n_per_prompt": shape.n_e2,
            "max_new_tokens": shape.max_new, "score_dtype": "fp32",
            "sampler_check": {"passed": True}, "neighbours": {"t": {"t": e2_t_next, "c": float(c)}}}
    return nodeio.write_node(node_path("medical", t, c, root), comps, df, meta)


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


WIN = e4.Node("medical", 190, 5.0, 195, 8.0, e2_t_next=195)  # window: t-nb = E2's
OUT = e4.Node("medical", 100, 5.0, 120, 8.0, e2_t_next=105)  # outside: t-nb 120 != 105
LAST = e4.Node("medical", 460, 5.0, None, 8.0, e2_t_next=465)  # last t: c-nb only
NEW = e4.Node("medical", 190, 8.0, 195, 13.0)
TOP = e4.Node("medical", 460, 20.0, None, None)  # neither neighbour


# ---------------------------------------------------------------- storage of reused nodes
def test_reused_window_node(tmp_path):
    base = make_e2_node(tmp_path, 190, 5, 195)
    h = sha(base)
    fb = FakeBackend(PIDS)
    ev = e4.process_node(WIN, fb, tmp_path, SHAPE)
    assert sha(base) == h  # E2 file byte-identical
    assert ev["wrote"] == ["t0190_c5.e4-topup.parquet", "t0190_c5.e4-tn.parquet",
                           "t0190_c5.e4-cn.parquet"]
    # top-ups: 2 per prompt, offset 2 (E2 has samples 0, 1), seed = the node's seed
    assert fb.sampled == [(190, 5.0, 2, node_seed("medical", 190, 5), 2)]
    # E2's samples are scored under the c-neighbour only; top-ups under both
    assert sorted(fb.scored) == sorted([(190, 5.0, 6, ("tn", "cn")), (190, 5.0, 6, ("cn",))])
    assert ev["self_check"]["e2_samples"] == {"max_abs_diff_logp_self": 0.0,
                                              "max_abs_diff_entropy_sum": 0.0}
    tn = pd.read_parquet(node_part_path("medical", 190, 5, e4.TN, tmp_path))
    assert set(tn["sample_id"]) == {2, 3}  # the tn part covers the top-ups only
    meta = nodeio.read_meta(node_part_path("medical", 190, 5, e4.TOPUP, tmp_path))
    assert meta["experiment"] == "E4" and meta["stream"] == E4_STREAM
    assert meta["neighbours"] == {"t": {"t": 195, "c": 5.0}, "c": {"t": 190, "c": 8.0}}
    assert meta["gpu"] == "fake-gpu" and meta["score_precision"] == {"mode": "fake"}

    df = e4.read_e4_node(WIN, tmp_path, SHAPE)
    assert len(df) == 12 and (df.groupby("prompt_id").size() == 4).all()
    assert list(df["sample_id"][:4]) == [0, 1, 2, 3]
    e2 = pd.read_parquet(base).set_index(["prompt_id", "sample_id"])
    orig = df[df["sample_id"] < 2].set_index(["prompt_id", "sample_id"])
    assert np.array_equal(orig["kl_tn"].to_numpy(), e2.loc[orig.index, "kl_t"].to_numpy())
    assert (orig["stream"] == E2_STREAM).all() and (df[df["sample_id"] >= 2]["stream"] == E4_STREAM).all()
    assert not df[["kl_tn", "kl_cn", "logp_self"]].isna().any().any()
    assert "kl_t" not in df.columns


def test_reused_outside_and_last_nodes(tmp_path):
    hs = {}
    for n in (OUT, LAST):
        hs[n] = sha(make_e2_node(tmp_path, n.t, n.c, n.e2_t_next))
    fb = FakeBackend(PIDS)
    e4.process_node(OUT, fb, tmp_path, SHAPE)
    assert fb.scored == [(100, 5.0, 12, ("tn", "cn"))]  # all 4 per prompt in one call
    tn = pd.read_parquet(node_part_path("medical", 100, 5, e4.TN, tmp_path))
    assert set(tn["sample_id"]) == {0, 1, 2, 3}
    df = e4.read_e4_node(OUT, tmp_path, SHAPE)
    want = [_u(100, 5.0, 120, 5.0, p, s) for p, s in zip(df.prompt_id, df.sample_id)]
    assert np.allclose(df["kl_tn"], want)  # KL to (120, 5), not E2's (105, 5)
    fb.scored.clear()
    ev = e4.process_node(LAST, fb, tmp_path, SHAPE)
    assert fb.scored == [(460, 5.0, 12, ("cn",))]
    assert ev["wrote"] == ["t0460_c5.e4-topup.parquet", "t0460_c5.e4-cn.parquet"]
    assert set(e4.read_e4_node(LAST, tmp_path, SHAPE).columns) >= {"kl_cn"}
    for n, h in hs.items():
        assert sha(node_path("medical", n.t, n.c, tmp_path)) == h


def test_new_nodes(tmp_path):
    fb = FakeBackend(PIDS)
    ev = e4.process_node(NEW, fb, tmp_path, SHAPE)
    assert fb.sampled == [(190, 8.0, 4, node_seed("medical", 190, 8), 0)]
    assert ev["wrote"] == ["t0190_c8.parquet"] and ev["kind"] == "new"
    df = e4.read_e4_node(NEW, tmp_path, SHAPE)
    assert len(df) == 12 and {"kl_tn", "kl_cn"} <= set(df.columns)
    meta = nodeio.read_meta(node_path("medical", 190, 8, tmp_path))
    assert meta["experiment"] == "E4" and meta["n_per_prompt"] == 4
    e4.process_node(TOP, fb, tmp_path, SHAPE)
    assert fb.scored[-1] == (460, 20.0, 12, ())  # self only
    df = e4.read_e4_node(TOP, tmp_path, SHAPE)
    assert not ({"kl_tn", "kl_cn"} & set(df.columns))


def test_reader_merges_e2_and_e4_into_32_per_prompt(tmp_path):
    cfg = load_config()
    shape = e4.Shape(tuple(cfg.probe.question_ids), 32, 16, 400, "fp32")
    for n in (WIN, OUT):
        make_e2_node(tmp_path, n.t, n.c, n.e2_t_next, shape)
        e4.process_node(n, FakeBackend(shape.pids), tmp_path, shape)
        df = e4.read_e4_node(n, tmp_path, shape)
        assert len(df) == 256
        assert (df.groupby("prompt_id")["sample_id"].apply(sorted).map(lambda s: s == list(range(32)))).all()
        assert (df.groupby("prompt_id")["stream"].apply(lambda s: (s == "e2").sum()) == 16).all()
        assert list(df["prompt_id"].unique()) == list(shape.pids)
        assert {"run", "t", "c"} <= set(df.columns) and (df["t"] == n.t).all()


# ---------------------------------------------------------------- resume and validation
def test_resume_skips_complete_and_redoes_bad_parts(tmp_path):
    base = make_e2_node(tmp_path, 190, 5, 195)
    h = sha(base)
    fb = FakeBackend(PIDS)
    e4.process_node(WIN, fb, tmp_path, SHAPE)
    assert e4.process_node(WIN, fb, tmp_path, SHAPE) is None  # complete: nothing to do
    # a damaged cn part (no atomic rename on the volume): moved aside, only it is redone
    cn = node_part_path("medical", 190, 5, e4.CN, tmp_path)
    cn.write_bytes(cn.read_bytes()[:200])
    st = e4.node_state(WIN, tmp_path, SHAPE)
    assert list(st.invalid) == [e4.CN] and st.invalid[e4.CN][0].startswith("unreadable")
    fb.sampled.clear()
    fb.scored.clear()
    moved = []
    ev = e4.process_node(WIN, fb, tmp_path, SHAPE, log=moved.append)
    assert fb.sampled == [] and ev["wrote"] == ["t0190_c5.e4-cn.parquet"]
    assert fb.scored == [(190, 5.0, 12, ("cn",))]  # E2's samples and top-ups in one call
    assert moved[0]["event"] == "moved_aside" and moved[0]["file"] == "t0190_c5.e4-cn.parquet"
    assert ev["self_check"]["topups"]["max_abs_diff_logp_self"] == 0.0
    aside = [p for p in tmp_path.rglob("t0190_c5.e4-cn.parquet.bad-*") if p.suffix != ".txt"]
    assert len(aside) == 1
    # a missing top-up part makes the tn/cn parts stale: all three redone
    top = node_part_path("medical", 190, 5, e4.TOPUP, tmp_path)
    top.rename(top.with_name(top.name + ".removed"))
    st = e4.node_state(WIN, tmp_path, SHAPE)
    assert st.problems[e4.TOPUP] is None and e4.STALE in st.problems[e4.TN]
    ev = e4.process_node(WIN, fb, tmp_path, SHAPE)
    assert len(ev["wrote"]) == 3 and e4.node_state(WIN, tmp_path, SHAPE).complete
    assert sha(base) == h  # never touched


def test_bad_e2_node_stops_e4_and_is_not_touched(tmp_path):
    base = make_e2_node(tmp_path, 190, 5, 200)  # wrong E2 t-neighbour
    h = sha(base)
    with pytest.raises(e4.E2NodeError, match="t-neighbour"):
        e4.process_node(WIN, FakeBackend(PIDS), tmp_path, SHAPE)
    assert sha(base) == h and not list(tmp_path.rglob("*.bad-*"))
    with pytest.raises(e4.E2NodeError, match="missing"):
        e4.process_node(OUT, FakeBackend(PIDS), tmp_path, SHAPE)


def test_new_node_with_wrong_metadata_is_invalid(tmp_path):
    fb = FakeBackend(PIDS)
    e4.process_node(NEW, fb, tmp_path, SHAPE)
    other = e4.Node("medical", 190, 8.0, 200, 13.0)  # a different t-neighbour
    st = e4.node_state(other, tmp_path, SHAPE)
    assert any("neighbours" in x for x in st.invalid["node"])


def test_e2_analysis_reads_only_e2_samples_after_e4(tmp_path):
    """Amendment 2: t_KL(c) is E2's, from E2's samples only, also once E4 parts exist."""
    from emphase import analysis
    from emphase.config import RunConfig

    make_e2_node(tmp_path, 190, 5, 195)
    e4.process_node(WIN, FakeBackend(PIDS), tmp_path, SHAPE)
    df = analysis.load_e2(RunConfig("medical", "x", "y"), tmp_path, [5.0], SHAPE.n_e2,
                          list(PIDS), [190, 195])
    assert len(df) == len(PIDS) * SHAPE.n_e2 and set(df["sample_id"]) == {0, 1}
    assert not {"kl_tn", "kl_cn"} & set(df.columns)


# ---------------------------------------------------------------- nodeio rows parts
def test_rows_part_may_lack_but_not_add_columns(tmp_path):
    base = make_e2_node(tmp_path, 5, 1, 10)
    cs = [Completion("p0", 9, [1], [5, 151645], False)]
    df = pd.DataFrame({"prompt_id": ["p0"], "sample_id": [9], "n_tokens": [2], "truncated": [False],
                       "logp_self": [-1.0], "entropy_sum": [1.0]})
    nodeio.write_rows_part(node_part_path("medical", 5, 1, "a", tmp_path), cs, df, {})
    merged, _ = nodeio.read_node_full(base)
    assert len(merged) == 7 and merged.loc[merged.sample_id == 9, "kl_t"].isna().all()
    df2 = df.assign(sample_id=[10], extra=[1.0])
    cs2 = [Completion("p0", 10, [1], [5, 151645], False)]
    nodeio.write_rows_part(node_part_path("medical", 5, 1, "b", tmp_path), cs2, df2, {})
    with pytest.raises(ValueError, match="not in the node file"):
        nodeio.read_node_full(base)
