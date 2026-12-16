"""Fast tests: node files can gain rows and score columns (E4) without rewriting the E2 file,
complete files are never overwritten, and top-up seeds are disjoint from E2's."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from emphase import nodeio
from emphase.config import RunConfig
from emphase.grids import e2_steps
from emphase.paths import node_part_path, node_path
from emphase.sample import Completion, plan_batches
from emphase.seeds import E2_STREAM, E4_STREAM, call_seed, node_seed

PIDS = ["p0", "p1", "p2"]


def comps(n_per: int, offset: int = 0) -> list[Completion]:
    return [Completion(p, offset + s, [1, 2, 3], [10 + s, 151645], False)
            for p in PIDS for s in range(n_per)]


def scores(cs: list[Completion], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"prompt_id": [c.prompt_id for c in cs],
                         "sample_id": [c.sample_id for c in cs],
                         "n_tokens": [len(c.completion_ids) for c in cs],
                         "truncated": [c.truncated for c in cs],
                         "logp_self": rng.normal(size=len(cs)),
                         "entropy_sum": rng.uniform(size=len(cs)),
                         "kl_t": rng.uniform(size=len(cs)), "naive_t": rng.normal(size=len(cs))})


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_node_gains_rows_and_columns_without_rewrite(tmp_path):
    base = node_path("medical", 190, 5, tmp_path)
    c0 = comps(2)
    nodeio.write_node(base, c0, scores(c0), {"experiment": "E2"})
    h0 = sha(base)
    # E4 top-up: samples 2-3 per prompt, a rows part.
    c1 = comps(2, offset=2)
    nodeio.write_rows_part(node_part_path("medical", 190, 5, "e4-topup", tmp_path), c1,
                           scores(c1, seed=1), {"experiment": "E4", "stream": "e4-topup"})
    # E4 c-neighbour scores for every sample, a cols part.
    allc = c0 + c1
    cols = pd.DataFrame({"prompt_id": [c.prompt_id for c in allc],
                         "sample_id": [c.sample_id for c in allc],
                         "kl_c": np.arange(len(allc), dtype=float)})
    nodeio.write_cols_part(node_part_path("medical", 190, 5, "e4-cnb", tmp_path), cols.iloc[::-1],
                           {"experiment": "E4"})
    assert sha(base) == h0  # the E2 file is untouched
    assert nodeio.is_complete(base, n_rows=len(c0))
    df, meta = nodeio.read_node_full(base)
    assert len(df) == len(allc) and set(meta["parts"]) == {"e4-topup", "e4-cnb"}
    assert sorted(df.groupby("prompt_id")["sample_id"].apply(list).iloc[0]) == [0, 1, 2, 3]
    got = df.set_index(["prompt_id", "sample_id"])["kl_c"]
    want = cols.set_index(["prompt_id", "sample_id"])["kl_c"]
    assert got.sort_index().equals(want.sort_index())
    assert df["kl_t"].notna().all()


def test_complete_files_are_never_overwritten(tmp_path):
    base = node_path("medical", 0, 1, tmp_path)
    c0 = comps(1)
    nodeio.write_node(base, c0, scores(c0), {})
    with pytest.raises(FileExistsError):
        nodeio.write_node(base, c0, scores(c0), {})
    part = node_part_path("medical", 0, 1, "e4-topup", tmp_path)
    c1 = comps(1, offset=1)
    nodeio.write_rows_part(part, c1, scores(c1), {})
    with pytest.raises(FileExistsError):
        nodeio.write_rows_part(part, c1, scores(c1), {})


def test_bad_parts_are_rejected(tmp_path):
    base = node_path("medical", 5, 1, tmp_path)
    c0 = comps(1)
    nodeio.write_node(base, c0, scores(c0), {})
    clash = pd.DataFrame({"prompt_id": PIDS, "sample_id": [0, 0, 0], "kl_t": [0.0] * 3})
    nodeio.write_cols_part(node_part_path("medical", 5, 1, "bad", tmp_path), clash, {})
    with pytest.raises(ValueError, match="redefines"):
        nodeio.read_node_full(base)


def test_parts_are_not_confused_with_other_c(tmp_path):
    """t0010_c1.5.parquet (the node at c = 1.5) is not a part of t0010_c1.parquet."""
    a, b = node_path("medical", 10, 1, tmp_path), node_path("medical", 10, 1.5, tmp_path)
    c0 = comps(1)
    nodeio.write_node(a, c0, scores(c0), {})
    nodeio.write_node(b, c0, scores(c0), {})
    assert nodeio.part_paths(a) == []
    with pytest.raises(ValueError):
        node_part_path("medical", 10, 1, "5")  # part names start with a letter


# ---------------------------------------------------------------- seeds for top-ups
def test_call_seed_definition_and_range():
    import hashlib as h

    d = h.sha256(b"12345|e2|0").digest()
    assert call_seed(12345, "e2", 0) == int.from_bytes(d[:8], "big") % 2**63
    with pytest.raises(ValueError):
        call_seed(1, "a|b", 0)


def test_topup_seeds_disjoint_from_e2_on_the_real_grids():
    runs = {"medical": RunConfig("medical", "x", "y", t_rot=190, t_max=475),
            "finance": RunConfig("finance", "x", "y", t_rot=190, t_max=475),
            "sports": RunConfig("sports", "x", "y", t_rot=225, t_max=565)}
    e2, topup, n_pairs = set(), set(), 0
    for name, rc in runs.items():
        for t in e2_steps(rc, checkpoints=range(0, 800, 5)):
            for c in (1, 2, 3, 5, 8, 13, 20):
                ns = node_seed(name, t, c)
                for i in range(130):  # >= the most calls a node can have (8 x 16 rows of 1)
                    n_pairs += 1
                    e2.add(call_seed(ns, E2_STREAM, i))
                    topup.add(call_seed(ns, E4_STREAM, i))
    assert not e2 & topup
    assert len(e2) == len(topup) == n_pairs  # no collisions within a stream either


def test_plan_batches_offsets_and_check_split():
    plan = plan_batches(PIDS, 4, prompts_per_batch=3, batch_size=12, check_max_rows=5)
    assert [len(b) for b in plan] == [5, 7]
    assert sorted(s for b in plan for _, s in b) == sorted(list(range(4)) * 3)
    plan = plan_batches(PIDS, 4, prompts_per_batch=1, batch_size=2, check_max_rows=16,
                        sample_offset=16)
    assert {s for b in plan for _, s in b} == {16, 17, 18, 19}
    assert len(plan) == 6
