"""Fast tests for the pre-launch hardening (2026-11-27): full validation of node files on
resume, move-aside instead of overwrite, one-pod-per-(run, c) locks, and the session-start
comparison of the node listing with the jsonl log."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from emphase import nodeio, nodelock
from emphase.paths import node_path
from emphase.sample import Completion

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import preflight_nodes  # noqa: E402

PIDS = ["p0", "p1"]
N_PER = 3
META = {"experiment": "E2", "run": "medical", "t": 190, "c": 5.0, "seed": 1, "n_prompts": 2,
        "n_per_prompt": N_PER, "max_new_tokens": 400, "score_dtype": "fp32",
        "sampler_check": {"passed": True, "checked_rows": 3, "call_index": 0}}


def make(path: Path, meta: dict = META, n_per: int = N_PER) -> Path:
    cs = [Completion(p, s, [1, 2], [10 + s, 151645], False) for p in PIDS for s in range(n_per)]
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"prompt_id": [c.prompt_id for c in cs], "sample_id": [c.sample_id for c in cs],
                       "n_tokens": [2] * len(cs), "truncated": [False] * len(cs),
                       "logp_self": rng.normal(size=len(cs)), "entropy_sum": rng.uniform(size=len(cs)),
                       "kl_t": rng.uniform(size=len(cs)), "naive_t": rng.normal(size=len(cs))})
    return nodeio.write_node(path, cs, df, meta)


def check(p: Path) -> list[str]:
    return nodeio.validate_node(p, n_rows=len(PIDS) * N_PER,
                                expect={"experiment": "E2", "run": "medical", "t": 190, "c": 5},
                                extra_cols=("kl_t", "naive_t"))


def test_valid_node_passes(tmp_path):
    assert check(make(node_path("medical", 190, 5, tmp_path))) == []


def test_truncated_file_fails(tmp_path):
    p = make(node_path("medical", 190, 5, tmp_path))
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])  # a partial file at the final path (no atomic rename)
    assert check(p)[0].startswith("unreadable")


def test_wrong_rows_and_metadata_fail(tmp_path):
    p = make(node_path("medical", 190, 5, tmp_path), n_per=2)
    assert any("expected 6" in x for x in check(p))
    q = make(node_path("medical", 195, 5, tmp_path), meta={**META, "t": 195})
    assert any("metadata t=195" in x for x in check(q))
    r = make(node_path("medical", 200, 5, tmp_path),
             meta={k: v for k, v in META.items() if k != "score_dtype"})
    assert any("lacks ['score_dtype']" in x for x in check(r))
    s = make(node_path("medical", 205, 5, tmp_path), meta={**META, "sampler_check": {"passed": False}})
    assert any("sampler check" in x for x in check(s))


def test_existing_file_is_never_overwritten_and_bad_file_moves_aside(tmp_path):
    p = make(node_path("medical", 190, 5, tmp_path))
    p.write_bytes(p.read_bytes()[:100])  # damaged, not complete
    with pytest.raises(FileExistsError):
        make(p)  # even an incomplete file is never replaced silently
    dst = nodeio.move_aside(p, "unreadable: test")
    assert not p.exists() and dst.exists() and ".bad-" in dst.name
    assert dst.with_name(dst.name + ".reason.txt").read_text(encoding="utf-8").startswith("unreadable")
    assert check(make(p)) == []  # redone
    assert preflight_nodes.listed_nodes(p.parent) == {(190, "5")}  # moved-aside files not listed


def test_lock_refuses_fresh_foreign_owner_and_allows_stale_or_own(tmp_path):
    lp = nodelock.lock_path(tmp_path, 5)
    nodelock.write(lp, "medical", 5, time.time(), me="pod-A")
    with pytest.raises(nodelock.LockedByOther):
        nodelock.check(lp, me="pod-B")
    nodelock.check(lp, me="pod-A")  # same pod: allowed
    lock = json.loads(lp.read_text())
    nodelock.check(lp, me="pod-B", now=lock["heartbeat"] + nodelock.STALE_SECONDS + 1)  # stale
    nodelock.release(lp, me="pod-A")
    assert not lp.exists()


def test_preflight_compares_listing_with_log(tmp_path):
    d = tmp_path / "nodes"
    d.mkdir()
    for name in ["t0000_c5.parquet", "t0005_c5.parquet", "t0000_c1.parquet",
                 ".t0010_c5.parquet.tmp-1", "t0010_c5.parquet.bad-20261127T000000Z", ".lock_c5.json"]:
        (d / name).write_text("x")
    log = tmp_path / "e2.jsonl"
    ev = [{"event": "start"}, {"event": "node", "t": 0, "c": 5.0}, {"event": "node", "t": 5, "c": 5.0},
          {"event": "node", "t": 10, "c": 5.0},
          {"event": "moved_aside", "file": "t0010_c5.parquet"}, {"event": "node", "t": 0, "c": 1.0}]
    log.write_text("\n".join(json.dumps(e) for e in ev), encoding="utf-8")
    files, logged = preflight_nodes.listed_nodes(d), preflight_nodes.logged_nodes(log)
    assert files == {(0, "5"), (5, "5"), (0, "1")}
    assert preflight_nodes.compare(files, logged) == (set(), set())
    (d / "t0015_c5.parquet").write_text("x")  # a file without a node event
    extra, lost = preflight_nodes.compare(preflight_nodes.listed_nodes(d), logged)
    assert extra == {(15, "5")} and lost == set()


def _node8(root: Path, t: int, c: float) -> Path:
    pids = [f"q{i}" for i in range(8)]
    cs = [Completion(p, 0, [1, 2], [10, 151645], False) for p in pids]
    df = pd.DataFrame({"prompt_id": pids, "sample_id": [0] * 8, "n_tokens": [2] * 8,
                       "truncated": [False] * 8, "logp_self": [-1.0] * 8, "entropy_sum": [1.0] * 8,
                       "kl_t": [0.1] * 8, "naive_t": [0.1] * 8})
    meta = {**META, "t": t, "c": c, "n_prompts": 8, "n_per_prompt": 1,
            "neighbours": {"t": {"t": t + 5, "c": c}}, "timings": {"gen_seconds": 1.0}}
    return nodeio.write_node(node_path("medical", t, c, root), cs, df, meta)


def _run_preflight(root: Path, log: Path) -> int:
    old = sys.argv
    sys.argv = ["preflight_nodes.py", "--run", "medical", "--root", str(root), "--log", str(log),
                "--wait", "0", "--n-per-prompt", "1"]
    try:
        return preflight_nodes.main()
    finally:
        sys.argv = old


def test_preflight_accepts_one_node_lag_and_appends_event(tmp_path, monkeypatch):
    monkeypatch.setattr("emphase.runlog.LOCAL_DIR", tmp_path / "local")
    for t in (0, 5, 10):
        _node8(tmp_path, t, 5.0)
    log = tmp_path / "logs" / "e2_medical.jsonl"
    log.parent.mkdir()
    log.write_text("".join(json.dumps({"event": "node", "t": t, "c": 5.0}) + "\n" for t in (0, 5)))
    assert _run_preflight(tmp_path, log) == 0
    ev = [json.loads(x) for x in log.read_text().splitlines()]
    assert ev[-1]["t"] == 10 and ev[-1]["source"] == "preflight" and ev[-1]["t_next"] == 15
    assert preflight_nodes.logged_nodes(log) == {(0, "5"), (5, "5"), (10, "5")}


def test_preflight_fails_on_gap_of_two_or_fewer_files_than_events(tmp_path, monkeypatch):
    monkeypatch.setattr("emphase.runlog.LOCAL_DIR", tmp_path / "local")
    for t in (0, 5, 10):
        _node8(tmp_path, t, 5.0)
    log = tmp_path / "logs" / "e2_medical.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"event": "node", "t": 0, "c": 5.0}) + "\n")  # gap of two
    assert _run_preflight(tmp_path, log) == 1
    log.write_text("".join(json.dumps({"event": "node", "t": t, "c": 5.0}) + "\n"
                           for t in (0, 5, 10, 15)))  # an event without a file
    assert _run_preflight(tmp_path, log) == 1
