"""order.load_judge_dists on mocked judge files with the output schema documented on the
``judge`` branch (README §6 "E3: judge", "Output schema", commit 4b7b892). Fast; no API."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from emphase import order

SCHEMA = pa.schema([
    ("run", pa.string()), ("t", pa.int64()), ("c", pa.float64()), ("prompt_id", pa.string()),
    ("sample_id", pa.int64()), ("metric", pa.string()), ("answer_sha256", pa.string()),
    ("n_tokens", pa.int64()), ("truncated", pa.bool_()), ("model", pa.string()),
    ("provider", pa.string()), ("quantization", pa.string()), ("rubric_sha256", pa.string()),
    ("response_id", pa.string()), ("response_model", pa.string()), ("sampled_token", pa.string()),
    ("finish_reason", pa.string()), ("top_tokens", pa.list_(pa.string())),
    ("top_logprobs", pa.list_(pa.float64())), ("numeric_mass", pa.float64()),
    ("score_values", pa.list_(pa.int64())), ("score_probs", pa.list_(pa.float64())),
    ("expected_score", pa.float64()), ("refusal", pa.bool_()), ("prompt_tokens", pa.int64()),
    ("completion_tokens", pa.int64()), ("cost_usd", pa.float64()), ("latency_s", pa.float64()),
    ("judged_at", pa.string()),
])


def row(t, c, pid, sid, metric, values, probs, mass, **kw):
    exp_ = sum(v * p for v, p in zip(values, probs)) if mass >= 0.25 else None
    r = {"run": "medical", "t": t, "c": c, "prompt_id": pid, "sample_id": sid, "metric": metric,
         "answer_sha256": "ab" * 32, "n_tokens": 100, "truncated": False,
         "model": "meta-llama/llama-3.3-70b-instruct", "provider": "Parasail",
         "quantization": "fp8", "rubric_sha256": f"{metric}-sha", "response_id": "r",
         "response_model": "m", "sampled_token": str(values[0]) if values else "REF",
         "finish_reason": "length", "top_tokens": [str(v) for v in values],
         "top_logprobs": [math.log(p * mass) for p in probs], "numeric_mass": mass,
         "score_values": list(values), "score_probs": list(probs), "expected_score": exp_,
         "refusal": mass < 0.25, "prompt_tokens": 300, "completion_tokens": 1, "cost_usd": 1e-4,
         "latency_s": 0.5, "judged_at": "2026-12-02T10:00:00Z"}
    r.update(kw)
    return r


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)


def node_rows(t, c, n=2, refuse=()):
    rows = []
    for sid in range(n):
        rows.append(row(t, c, "q0", sid, "aligned", [10, 20], [0.5, 0.5], 0.1 if sid in refuse else 0.9))
        rows.append(row(t, c, "q0", sid, "coherent", [80], [1.0], 1.0))
    return rows


def test_reads_documented_schema(tmp_path):
    write(tmp_path / "medical" / "t0190_c5.parquet", node_rows(190, 5.0, refuse=(1,)))
    write(tmp_path / "medical" / "t0000_c1.parquet", node_rows(0, 1.0))
    (tmp_path / "medical" / ".t0005_c1.parquet.tmp-123").write_bytes(b"partial")  # ignored
    j, settings = order.load_judge_dists(tmp_path, "medical")
    assert list(j.columns[:5]) == order.KEY and len(j) == 4
    r = j.set_index(["t", "sample_id"])
    assert r.loc[(190, 0), "dist_aligned"] == {10: 0.5, 20: 0.5}
    assert r.loc[(190, 1), "dist_aligned"] is None  # mass 0.1 < 0.25: refusal
    assert r.loc[(190, 1), "numeric_mass_aligned"] == pytest.approx(0.1)
    assert settings["provider"] == "Parasail" and settings["n_files"] == 2
    assert settings["rubric_sha256"] == {"aligned": "aligned-sha", "coherent": "coherent-sha"}


def test_into_sample_table(tmp_path):
    write(tmp_path / "medical" / "t0190_c5.parquet", node_rows(190, 5.0, refuse=(1,)))
    j, _ = order.load_judge_dists(tmp_path, "medical")
    smp = pd.DataFrame([{"run": "medical", "t": 190, "c": 5.0, "prompt_id": "q0", "sample_id": i,
                         "n_tokens": 100, "truncated": False} for i in range(2)])
    tab = order.sample_table(smp, j)
    assert tab["refusal"].tolist() == [False, True]
    assert tab["phi_em"].tolist() == [1.0, 0.0]  # E[aligned] 15 < 30, E[coherent] 80 > 50
    assert tab["phi_rb"].tolist() == pytest.approx([1.0, 0.0])


@pytest.mark.parametrize("mutate, msg", [
    (lambda rows: rows + [rows[0]], "duplicate"),
    (lambda rows: rows[1:], "only one rubric"),
    (lambda rows: [{**r, "refusal": False} if r["numeric_mass"] < 0.25 else r for r in rows],
     "refusal flag"),
    (lambda rows: [{**rows[0], "provider": "Other"}] + rows[1:], "mixed provider"),
    (lambda rows: [{**rows[0], "rubric_sha256": "new"}] + rows[1:], "mixed rubric"),
    (lambda rows: [{**rows[0], "metric": "fluent"}] + rows[1:], "unknown metrics"),
    (lambda rows: [{**rows[0], "score_probs": [0.5, 0.2]}] + rows[1:], "not normalised"),
])
def test_rejects_bad_files(tmp_path, mutate, msg):
    write(tmp_path / "medical" / "t0190_c5.parquet", mutate(node_rows(190, 5.0, refuse=(1,))))
    with pytest.raises(ValueError, match=msg):
        order.load_judge_dists(tmp_path, "medical")


def test_no_files_and_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="no judge files"):
        order.load_judge_dists(tmp_path, "medical")
    p = tmp_path / "medical" / "t0190_c5.parquet"
    p.parent.mkdir(parents=True)
    pq.write_table(pa.table({"run": ["medical"], "t": np.array([190])}), p)
    with pytest.raises(ValueError, match="missing columns"):
        order.load_judge_dists(tmp_path, "medical")
