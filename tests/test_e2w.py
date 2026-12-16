"""E2w fast tests: phase targets, output files and their validation, the source manifest."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from emphase import e2w


def test_phase_targets_counts_and_disjoint():
    n = 95
    p1 = [e2w.phase_targets(i, n, 1) for i in range(n)]
    p2 = [e2w.phase_targets(i, n, 2) for i in range(n)]
    assert sum(map(len, p1)) == 1369  # 95 own-node + 1274 at offsets 1-7
    assert sum(map(len, p2)) == 1956  # offsets 8-19
    for i in range(n):
        assert i in p1[i] and not set(p1[i]) & set(p2[i])
        assert sorted(p1[i] + p2[i]) == [k for k in range(n) if abs(i - k) <= 19]
    assert e2w.phase_targets(0, n, 2) == list(range(8, 20))
    assert e2w.phase_targets(94, n, 1) == list(range(87, 95))


def _src(n_tokens=(3, 5, 1, 4)):
    rng = np.random.default_rng(0)
    lp_self = [-rng.random(k).astype(np.float32) for k in n_tokens]
    lp_next = [a - np.float32(0.01) for a in lp_self]
    logp = np.array([a.astype(np.float64).sum() for a in lp_self])
    naive = logp - np.array([a.astype(np.float64).sum() for a in lp_next])
    src = pd.DataFrame({"prompt_id": ["p0", "p0", "p1", "p1"], "sample_id": [0, 1, 0, 1],
                        "n_tokens": list(n_tokens), "truncated": False, "logp_self": logp,
                        "entropy_sum": 0.0, "kl_t": 0.0, "naive_t": naive})
    return src, lp_self, lp_next


def _meta(t, phase, targets):
    return {"experiment": "E2w", "run": e2w.RUN, "t": t, "c": e2w.C, "phase": phase,
            "targets": targets, "score_dtype": "fp32"}


def test_write_validate_roundtrip_and_reproduction(tmp_path):
    src, lp_self, lp_next = _src()
    lp = {10: lp_self, 15: lp_next, 5: [a * 2 for a in lp_self]}
    p = e2w.out_path(tmp_path, 10, 1)
    e2w.write_out(p, src, lp, _meta(10, 1, [5, 10, 15]))
    assert e2w.validate_out(p, src, 10, 1, [5, 10, 15], t_next=15) == []
    df, meta = e2w.read_out(p)
    assert meta["part_kind"] == "cols" and meta["n_rows"] == 4
    assert df["lp_t0010"].iloc[1].dtype == np.float32
    np.testing.assert_array_equal(df["lp_t0015"].iloc[3], lp_next[3])
    with pytest.raises(FileExistsError):  # never overwritten
        e2w.write_out(p, src, lp, _meta(10, 1, [5, 10, 15]))


@pytest.mark.parametrize("break_it, expect", [
    ("length", "token counts"), ("positive", "positive"), ("nan", "non-finite"),
    ("repro", "reproduction (self)"), ("next", "reproduction (next)"),
])
def test_validate_catches(tmp_path, break_it, expect):
    src, lp_self, lp_next = _src()
    lp_self = [a.copy() for a in lp_self]
    lp_next = [a.copy() for a in lp_next]
    if break_it == "length":
        lp_self[1] = lp_self[1][:-1]
    elif break_it == "positive":
        lp_self[0][0] = 0.5
    elif break_it == "nan":
        lp_next[2][0] = np.nan
    elif break_it == "repro":
        lp_self[3][0] -= 1e-3
    elif break_it == "next":
        lp_next[0][0] += 1e-3
    p = e2w.out_path(tmp_path, 10, 1)
    e2w.write_out(p, src, {10: lp_self, 15: lp_next}, _meta(10, 1, [10, 15]))
    problems = e2w.validate_out(p, src, 10, 1, [10, 15], t_next=15)
    assert any(expect in x for x in problems), problems


def test_validate_targets_and_order(tmp_path):
    src, lp_self, lp_next = _src()
    p = e2w.out_path(tmp_path, 10, 2)
    e2w.write_out(p, src, {50: lp_self, 55: lp_next}, _meta(10, 2, [50, 55]))
    assert e2w.validate_out(p, src, 10, 2, [50, 55]) == []  # no own node: no reproduction check
    assert any("missing columns" in x for x in e2w.validate_out(p, src, 10, 2, [50, 55, 60]))
    assert any("metadata targets" in x or "unexpected" in x
               for x in e2w.validate_out(p, src, 10, 2, [50]))
    swapped = src.iloc[[1, 0, 2, 3]].reset_index(drop=True)
    assert any("samples differ" in x for x in e2w.validate_out(p, swapped, 10, 2, [50, 55]))


def test_check_sources(tmp_path):
    d = tmp_path / "data" / "nodes" / e2w.RUN
    d.mkdir(parents=True)
    for t in (0, 5):
        (d / f"t{t:04d}_c1.parquet").write_bytes(f"node {t}".encode())
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"files": {
        f"data/nodes/{e2w.RUN}/t0000_c1.parquet": e2w.sha256_file(d / "t0000_c1.parquet"),
        f"data/nodes/{e2w.RUN}/t0005_c1.parquet": "0" * 64}}))
    res = e2w.check_sources(man, tmp_path, [0, 5, 10])
    assert res["checked"] == [f"data/nodes/{e2w.RUN}/t0000_c1.parquet"]
    assert res["changed"] == [f"data/nodes/{e2w.RUN}/t0005_c1.parquet"]
    assert res["not_in_manifest"] == [f"data/nodes/{e2w.RUN}/t0010_c1.parquet"]
