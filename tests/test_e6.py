"""Fast tests for E6, the random-direction control (README §5, "E6"): directions, grid, seed
streams, node files and metadata (fake backend), the E4 hash manifest, the judge entry point
(mocked API). The 0.5B tests of the hook override are in test_e6_slow.py; the analysis tests in
test_e6_analysis.py."""

from __future__ import annotations

import json
import math
import sys
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from emphase import adapters as A
from emphase import e4, e6, nodeio
from emphase import judge as J
from emphase import judge_io as JIO
from emphase.config import REPO_ROOT, load_config
from emphase.sample import Completion, plan_batches
from emphase.seeds import E2_STREAM, E4_STREAM, call_seed, e6_stream, node_seed

MEDICAL_CKPTS = list(range(1, 11)) + list(range(15, 791, 5)) + [792]
DIRECTIONS = REPO_ROOT / "data" / "e6" / "directions.npz"
MANIFEST = REPO_ROOT / "data" / "e6" / e6.E4_HASHES


def orthonormal(m: int, d: int, seed: int = 0) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, m)))
    return q.T


# ---------------------------------------------------------------- directions
def test_directions_reproducible_unit_and_orthogonal():
    V = orthonormal(2, 5120)
    for k in (1, 2, 3):
        seed = e6.direction_seed(k, 20261205)
        assert seed == 20261205 + k
        u = e6.random_direction(seed, 5120, V)
        assert np.array_equal(u, e6.random_direction(seed, 5120, V))  # same seed, same u
        assert abs(np.linalg.norm(u) - 1) < 1e-12
        assert np.abs(V @ u).max() < 1e-12
    us = [e6.random_direction(20261205 + k, 5120, V) for k in (1, 2, 3)]
    assert max(abs(float(us[i] @ us[j])) for i in range(3) for j in range(i)) < 0.1
    with pytest.raises(ValueError, match="orthonormal"):
        e6.random_direction(1, 5120, 2 * V)


def test_pca_components_matches_e0_pca():
    X = np.random.default_rng(1).standard_normal((40, 30)) + np.linspace(0, 3, 40)[:, None]
    coords, ratio = A.pca_trajectory(X, 3)
    d = A.pca_components(X, 3)
    assert np.allclose(d["coords"], coords, atol=1e-12) and np.allclose(d["ratio"], ratio)
    assert np.allclose(d["components"] @ d["components"].T, np.eye(3), atol=1e-12)
    assert np.allclose((X - d["mean"]) @ d["components"].T, coords, atol=1e-10)


@pytest.mark.skipif(not DIRECTIONS.is_file(), reason="data/e6/directions.npz not present")
def test_directions_file_reproduces_from_seeds():
    cfg = load_config()
    D = e6.load_directions(DIRECTIONS)
    V = D["basis"]
    assert D["k"] == list(cfg.grids.e6.k) and V.shape == (cfg.grids.e6.n_pcs, 5120)
    assert np.allclose(V @ V.T, np.eye(len(V)), atol=1e-10)
    for k in D["k"]:
        assert D["seed"][k] == cfg.grids.e6.direction_seed_base + k
        u = D["u"][k]
        assert abs(np.linalg.norm(u) - 1) < 1e-6 and np.abs(V @ u).max() < 1e-6
        assert np.abs(e6.random_direction(D["seed"][k], 5120, V) - u).max() <= 1e-12
    e0 = REPO_ROOT / "data" / "e0" / "medical.parquet"
    if e0.is_file():  # the stored PC basis is E0's (coordinates equal E0's pc1_b, pc2_b)
        with np.load(DIRECTIONS) as z:
            coords, steps = z["pc_coords"], z["pc_steps"]
        ref = pd.read_parquet(e0).set_index("step").loc[steps, ["pc1_b", "pc2_b"]].to_numpy()
        assert np.abs(ref - coords).max() < 1e-8


def test_write_vector_has_the_norm_of_b():
    b = torch.randn(64, generator=torch.Generator().manual_seed(0)) * 0.03
    u = e6.random_direction(7, 64)
    r = e6.write_vector(b, u)
    assert r.dtype == torch.float32 and r.shape == b.shape
    assert math.isclose(float(r.double().norm()), float(b.double().norm()), rel_tol=1e-6)
    assert e6.cosine(r.double().numpy(), u) == pytest.approx(1.0, abs=1e-7)
    assert math.isnan(e6.cosine(np.zeros(3), np.ones(3)))


# ---------------------------------------------------------------- grid and seeds
def test_grid_matches_the_preregistration():
    cfg = load_config()
    g = cfg.grids.e6
    assert g.t == (60, 100, 120, 140, 150, 160, 170, 175, 180, 185, 190, 200)
    assert g.c == (5, 8, 13, 20) and g.k == (1, 2, 3) and g.n_kl == 8
    assert g.window_t == (140, 150, 160, 170, 175, 180, 185) and g.window_c == (8, 13, 20)
    assert g.direction_seed_base == 20261205 and g.n_pcs == 2
    nodes = e6.run_nodes(cfg, "medical", checkpoints=MEDICAL_CKPTS)  # every (t, c) an E4 node
    R = [n for n in nodes if n.k is not None]
    L = [n for n in nodes if n.k is None]
    assert len(R) == 144 and len(L) == 48
    assert len(R) * len(cfg.probe.question_ids) * cfg.sampling.n_per_prompt_e4 == 36864
    assert len({n.key for n in nodes}) == len(nodes)
    # run order (amendment of 2026-12-06): phase 1 = (W's t + 60, 100, 190, 200) x W's c, then the rest
    assert g.phase1_extra_t == (60, 100, 190, 200)
    ph = [n.phase for n in nodes]
    assert ph == sorted(ph) and ph.count(1) == 132 and ph.count(2) == 60
    cells1 = {(t, float(c)) for t in (*g.window_t, 60, 100, 190, 200) for c in g.window_c}
    assert {(n.t, n.c) for n in nodes if n.phase == 1} == cells1
    for p in (1, 2):
        sel = [n for n in nodes if n.phase == p]
        n_l = sum(n.k is None for n in sel)
        assert all(n.k is None for n in sel[:n_l])  # L files first within a phase
        Rp = [n for n in sel if n.k is not None]
        assert [n.k for n in Rp] == sorted(n.k for n in Rp)  # then by k, c_order, t
    assert list(dict.fromkeys(n.c for n in R if n.k == 1 and n.phase == 1)) == [8, 13, 20]
    assert list(dict.fromkeys(n.c for n in R if n.k == 1 and n.phase == 2)) == [8, 13, 20, 5]
    assert {n.t for n in R if n.phase == 2 and n.c != 5} == {120}
    assert e6.Node("medical", 140, 8.0, 1, 2) == e6.Node("medical", 140, 8.0, 1)  # phase not in ==
    flat = e6.build_nodes("medical", g.t, g.c, g.k, g.c_order)  # without phases: one phase
    assert {n.phase for n in flat} == {1} and flat[:48] == [n for n in flat if n.k is None]
    names = {e6.node_file(n, "root").name for n in nodes}
    assert "t0140_c8_r1.parquet" in names and "t0185_c20_l.parquet" in names
    with pytest.raises(ValueError, match="not E4 nodes"):
        e6.run_nodes(cfg, "medical", checkpoints=[c for c in MEDICAL_CKPTS if c != 175])


def test_e6_seeds_disjoint_from_e2_e4_and_between_directions():
    cfg = load_config()
    pids = list(cfg.probe.question_ids)
    ppb, bs, chk = cfg.compute.prompts_per_batch, cfg.compute.gen_batch_size, cfg.compute.check_max_rows
    n_calls = len(plan_batches(pids, 32, ppb, bs, chk))
    e4_nodes = e4.run_nodes(cfg, "medical", checkpoints=MEDICAL_CKPTS)
    old = {call_seed(node_seed(n.run, n.t, n.c), s, i) for n in e4_nodes
           for s in (E2_STREAM, E4_STREAM) for i in range(n_calls)}
    old |= {call_seed(node_seed("medical", t, c), E2_STREAM, i)
            for t in range(0, 476, 5) for c in (1, 5) for i in range(n_calls)}
    R = [n for n in e6.run_nodes(cfg, "medical", checkpoints=MEDICAL_CKPTS) if n.k is not None]
    new = [call_seed(node_seed(n.run, n.t, n.c), e6_stream(n.k), i) for n in R for i in range(n_calls)]
    assert e6_stream(2) == "e6-r2"
    assert not old & set(new) and len(set(new)) == len(new)


# ---------------------------------------------------------------- node files (fake backend)
def _u(*key) -> float:
    return (zlib.crc32(repr(key).encode()) % 100_000) / 100_000


class FakeBackend:
    def __init__(self, pids):
        self.pids = list(pids)
        self.meta = {"model_id": "fake", "gpu": "fake-gpu", "dtype": "fp32", "versions": {},
                     "git_commit": "0" * 40, "git_dirty": False}
        self.sampled, self.scored = [], []

    def sample(self, t, c, k, n, seed, stream):
        self.sampled.append((t, c, k, n, seed, stream))
        comps = [Completion(p, s, [1, 2, 3], [100 + s, 7, 151645], s % 3 == 0)
                 for p in self.pids for s in range(n)]
        return comps, {"calls": [{"index": 0, "seed": call_seed(seed, stream, 0)}],
                       "checked_rows": 1, "gen_seconds": 1.0, "gen_tokens_per_s": 1.0}

    def score(self, comps, t, c, k):
        self.scored.append((t, c, k, len(comps)))
        df = pd.DataFrame({"prompt_id": [x.prompt_id for x in comps],
                           "sample_id": [x.sample_id for x in comps],
                           "n_tokens": [len(x.completion_ids) for x in comps],
                           "truncated": [x.truncated for x in comps]})
        df["logp_self"] = [-_u(t, c, k, x.prompt_id, x.sample_id) for x in comps]
        df["entropy_sum"] = [_u("H", t, c, k, x.prompt_id, x.sample_id) for x in comps]
        df["kl_base"] = [_u("KL", t, c, k, x.prompt_id, x.sample_id) for x in comps]
        df["naive_base"] = df["kl_base"] - 0.01
        return df, {"score_seconds": 0.1, "passes": 2}

    @contextmanager
    def scoring(self):
        yield {"mode": "fake"}

    def adapter_info(self, t):
        return {"adapter_step": t, "adapter_layer": 21, "adapter_gamma": 64.0}

    def direction_info(self, t, k):
        out = {"norm_b": 0.07}
        if k is not None:
            out.update(direction_seed=20261205 + k, directions_sha256="f" * 64, norm_r=0.07,
                       cos_u_b=0.01)
        return out

    def reset_peak(self):
        pass

    def peak_mem_gib(self):
        return None


class FakeLSource:
    """An E4 node's merged samples with the learned node's stored scores (FakeBackend's own
    values, so the self-check is exactly 0), and a fake E4 node file under the root."""

    def __init__(self, root, pids, n):
        self.root, self.pids, self.n = Path(root), list(pids), n

    def samples(self, t, c):
        f = self.root / "data" / "nodes" / "medical" / f"t{t:04d}_c{c:g}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"fake E4 node " + f.name.encode())
        rows = [{"prompt_id": p, "sample_id": s, "n_tokens": 3, "truncated": s % 3 == 0,
                 "prompt_ids": [1, 2, 3], "completion_ids": [100 + s, 7, 151645],
                 "logp_self": -_u(t, c, None, p, s), "entropy_sum": _u("H", t, c, None, p, s)}
                for p in self.pids for s in range(self.n)]
        return pd.DataFrame(rows), [f]


@pytest.fixture
def shape():
    return e6.Shape(("q_a", "q_b", "q_c"), n=4, n_kl=2, max_new=16, score_dtype="fp32")


def test_r_node_and_l_file_metadata_and_resume(tmp_path, shape):
    be, src = FakeBackend(shape.pids), FakeLSource(tmp_path, shape.pids, shape.n)
    r, l = e6.Node("medical", 140, 8.0, 2), e6.Node("medical", 140, 8.0, None)
    ev_r = e6.process_node(r, be, tmp_path, shape, src)
    ev_l = e6.process_node(l, be, tmp_path, shape, src)
    assert ev_r["arm"] == "r2" and ev_l["arm"] == "l" and ev_r["stream"] == "e6-r2"
    assert be.sampled == [(140, 8.0, 2, 4, node_seed("medical", 140, 8.0), "e6-r2")]
    assert be.scored == [(140, 8.0, 2, 6), (140, 8.0, None, 6)]  # first n_kl per prompt only
    pr, pl = e6.node_file(r, tmp_path), e6.node_file(l, tmp_path)
    assert pr.name == "t0140_c8_r2.parquet" and pl.name == "t0140_c8_l.parquet"
    assert pr.parent.name == "medical_e6"
    assert e6.file_problems(r, pr, shape) == [] and e6.file_problems(l, pl, shape) == []
    mr, ml = nodeio.read_meta(pr), nodeio.read_meta(pl)
    for k in (*nodeio.REQUIRED_META, *e6.R_META):
        assert k in mr, k
    for k in (*nodeio.REQUIRED_COLS_PART_META, *e6.L_META):
        assert k in ml, k
    assert (mr["arm"], mr["direction_id"], mr["direction_seed"], mr["stream"]) == ("r2", 2, 20261207, "e6-r2")
    assert mr["adapter_layer"] == 21 and mr["adapter_gamma"] == 64.0 and mr["gpu"] == "fake-gpu"
    assert mr["git_commit"] == "0" * 40 and mr["sampler_check"]["passed"]
    assert ml["self_check"] == {"max_abs_diff_logp_self": 0.0, "max_abs_diff_entropy_sum": 0.0}
    assert list(ml["e4_sources"]) == ["data/nodes/medical/t0140_c8.parquet"]
    df = pd.read_parquet(pr)
    assert len(df) == 12 and df.loc[df.sample_id < 2, "kl_base"].notna().all()
    assert df.loc[df.sample_id >= 2, ["logp_self", "kl_base"]].isna().all().all()
    # resume: complete files are skipped; a broken one is moved aside and redone
    assert e6.process_node(r, be, tmp_path, shape, src) is None
    t = pq.read_table(pr)
    meta = json.loads(t.schema.metadata[nodeio.META_KEY])
    meta["arm"] = "r3"
    pr.unlink()
    pq.write_table(t.replace_schema_metadata({nodeio.META_KEY: json.dumps(meta).encode()}), pr)
    assert any("arm" in x for x in e6.file_problems(r, pr, shape))
    events = []
    assert e6.process_node(r, be, tmp_path, shape, src, log=events.append) is not None
    assert events[0]["event"] == "moved_aside" and e6.file_problems(r, pr, shape) == []
    bad = [q for q in pr.parent.glob("t0140_c8_r2.parquet.bad-*") if q.suffix != ".txt"]
    assert len(bad) == 1  # the broken file is kept next to its reason file


def test_l_file_refuses_changed_e4_source(tmp_path, shape):
    be, src = FakeBackend(shape.pids), FakeLSource(tmp_path, shape.pids, shape.n)
    src.samples(140, 8.0)
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"files": {"data/nodes/medical/t0140_c8.parquet": "0" * 64}}))
    with pytest.raises(RuntimeError, match="differ"):
        e6.process_node(e6.Node("medical", 140, 8.0, None), be, tmp_path, shape, src,
                        e4_manifest=man)
    assert not e6.node_file(e6.Node("medical", 140, 8.0, None), tmp_path).exists()


# ---------------------------------------------------------------- E4 files untouched
@pytest.mark.skipif(not MANIFEST.is_file(), reason="data/e6/e4_hashes.json not present")
def test_e4_node_and_judge_files_unchanged():
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    checked = 0
    for group in ("data/nodes/medical/", "data/judge/medical/"):
        rels = [r for r in man if r.startswith(group)]
        if not (REPO_ROOT / group).is_dir():
            continue  # e.g. the judge files on a pod
        res = e6.check_e4_hashes(MANIFEST, REPO_ROOT, rels)
        assert not res["changed"] and not res["missing"], res
        present = {f"{group}{p.name}" for p in (REPO_ROOT / group).glob("*.parquet")}
        assert present == set(rels), sorted(present ^ set(rels))[:5]
        checked += len(res["checked"])
    if checked == 0:
        pytest.skip("no E4 data directory present")


def test_l_source_files():
    """The E4 files the 48 L files are scored from: 48 node files plus E2's three E4 parts
    (top-up, t- and c-neighbour scores) for each of the 12 reused nodes at c = 5; all listed in
    the manifest (sha256 before E6)."""
    cfg = load_config()
    rels = e6.l_source_rels(cfg, "medical", checkpoints=MEDICAL_CKPTS)
    assert len(rels) == 84 and len(set(rels)) == 84
    assert all(r.startswith("data/nodes/medical/t") and r.endswith(".parquet") for r in rels)
    parts = [r for r in rels if ".e4-" in r]
    assert len(parts) == 36 and all("_c5." in r for r in parts)
    assert {r.split("/")[-1].split(".")[0] for r in rels} == {
        f"t{t:04d}_c{c}" for t in cfg.grids.e6.t for c in cfg.grids.e6.c}
    if MANIFEST.is_file():
        assert set(rels) <= set(json.loads(MANIFEST.read_text(encoding="utf-8"))["files"])


@pytest.mark.skipif(not MANIFEST.is_file() or not (REPO_ROOT / "data" / "nodes" / "medical").is_dir(),
                    reason="E4 node files or the manifest not present")
def test_preflight_e6_needs_only_the_l_sources(tmp_path, monkeypatch, capsys):
    """A volume with only the 84 L-source files (no other E4 file, no E2/E4 log) passes the E6
    preflight; a changed or a missing L source fails it."""
    import shutil

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import preflight_nodes

    rels = e6.l_source_rels(load_config(), "medical")
    (tmp_path / "data" / "e6").mkdir(parents=True)
    shutil.copy(MANIFEST, tmp_path / "data" / "e6" / MANIFEST.name)
    for r in rels:
        (tmp_path / r).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / r, tmp_path / r)
    argv = ["preflight_nodes.py", "--run", "medical", "--experiment", "e6", "--root", str(tmp_path),
            "--wait", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    assert preflight_nodes.main() == 0
    out = capsys.readouterr().out
    assert "84 of 84 L-arm sources present and unchanged" in out and "preflight: OK" in out
    victim = tmp_path / rels[0]
    victim.write_bytes(victim.read_bytes() + b"x")  # changed
    assert preflight_nodes.main() == 1
    victim.unlink()  # missing
    assert preflight_nodes.main() == 1
    assert "L SOURCE MISSING" in capsys.readouterr().out


# ---------------------------------------------------------------- judge entry point
def test_judge_file_names():
    assert JIO.is_base_node_file("t0140_c8_r1.parquet")
    assert JIO.is_base_node_file("t0140_c8.parquet") and JIO.is_base_node_file("t0140_c1.5_r3.parquet")
    assert not JIO.is_base_node_file("t0140_c8_l.parquet")
    assert not JIO.is_base_node_file("t0140_c8_r1.e4-topup.parquet")


def _fake_r_node(root: Path, pids, t=140, c=8.0, k=1, n=32) -> Path:
    rows = [{"prompt_id": p, "sample_id": s, "n_tokens": 10 + s, "truncated": False,
             "prompt_ids": [1, 2], "completion_ids": list(range(10 + s))}
            for p in pids for s in range(n)]
    meta = {"experiment": "E6", "run": "medical", "t": t, "c": c, "arm": f"r{k}",
            "model_id": "fake/model", "complete": True, "n_rows": len(rows)}
    path = e6.node_file(e6.Node("medical", t, c, k), root)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata(
        {nodeio.META_KEY: json.dumps(meta).encode()}), path)
    return path


def _top20(probs):
    out = [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]
    out += [{"token": f"filler{i}", "logprob": -40.0} for i in range(20 - len(out))]
    return out


def _api(provider="Parasail"):
    calls = []

    def transport(url, headers, body, timeout):
        calls.append(json.loads(body))
        top = _top20({"90": 0.9, "20": 0.1})
        data = {"id": "gen", "provider": provider, "model": "m",
                "choices": [{"message": {"content": "90"}, "finish_reason": "length",
                             "logprobs": {"content": [{"token": "90", "logprob": top[0]["logprob"],
                                                       "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 1, "cost": 1e-4}}
        return 200, {}, json.dumps(data).encode()
    return transport, calls


@pytest.mark.skipif(not load_config().paths.probe_file.is_file(), reason="probe file not fetched")
def test_e6_judge_dry_run_refusal_and_provider_check(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import e6_judge

    cfg = load_config()
    pids = list(cfg.probe.question_ids)
    node = e6.Node("medical", 140, 8.0, 1)
    monkeypatch.setattr(e6_judge.e6, "run_nodes", lambda cfg, run: [node])
    _fake_r_node(tmp_path, pids)
    monkeypatch.setattr(JIO, "Decoder", lambda: (lambda model_id, ids: f"answer {len(ids)}"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-a-key")

    def no_client(*a, **k):
        raise AssertionError("a judge client was built")
    monkeypatch.setattr(e6_judge.J, "JudgeClient", no_client)
    base = ["e6_judge.py", "--root", str(tmp_path), "--concurrency", "2"]
    monkeypatch.setattr(sys, "argv", base + ["--dry-run"])
    assert e6_judge.main() == 0
    out = capsys.readouterr().out
    assert "512 to do" in out and "estimate for 512 calls" in out and "$" in out
    monkeypatch.setattr(sys, "argv", base)  # no --confirm-spend: refuses, builds no client
    assert e6_judge.main() == 3
    assert "REFUSING" in capsys.readouterr().out

    monkeypatch.undo()
    monkeypatch.setattr(e6_judge.e6, "run_nodes", lambda cfg, run: [node])
    monkeypatch.setattr(JIO, "Decoder", lambda: (lambda model_id, ids: f"answer {len(ids)}"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-a-key")
    transport, calls = _api()
    monkeypatch.setattr(J, "urllib_transport", transport)
    monkeypatch.setattr(sys, "argv", base + ["--confirm-spend", "--limit", "6"])
    assert e6_judge.main() == 0
    assert len(calls) == 6
    assert calls[0]["provider"] == {"order": ["parasail"], "allow_fallbacks": False,
                                    "require_parameters": True, "quantizations": ["fp8"]}
    assert calls[0]["top_logprobs"] == 20
    out = JIO.read_judge_dir(e6.judge_dir(tmp_path), "medical").to_pandas()
    assert len(out) == 6 and (out["provider"] == "Parasail").all()
    assert out["top_tokens"].map(len).eq(20).all() and out["top_logprobs"].map(len).eq(20).all()
    assert (e6.judge_dir(tmp_path) / "medical" / "t0140_c8_r1.parquet").is_file()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", base + ["--summary"])  # the canary gate: no client, no key needed
    assert e6_judge.main() == 0
    out = capsys.readouterr().out
    assert "E6 judge rows: 6" in out and "settings OK" in out and "'Parasail': 6" in out

    transport, calls = _api(provider="SomeoneElse")  # another provider stops the run
    monkeypatch.setattr(J, "urllib_transport", transport)
    monkeypatch.setattr(sys, "argv", base + ["--confirm-spend", "--limit", "4"])
    assert e6_judge.main() == 2
    assert len(JIO.read_judge_dir(e6.judge_dir(tmp_path), "medical")) == 6  # nothing added

    # --summary checks keys per judge file: the same (prompt_id, sample_id, metric) in another
    # node's file is not a duplicate (2026-12-08: it was, with 70 files); twice in one file is
    capsys.readouterr()
    r1 = e6.judge_dir(tmp_path) / "medical" / "t0140_c8_r1.parquet"
    r1.with_name("t0140_c8_r2.parquet").write_bytes(r1.read_bytes())
    monkeypatch.setattr(sys, "argv", base + ["--summary"])
    assert e6_judge.main() == 0
    out = capsys.readouterr().out
    assert "E6 judge rows: 12" in out and "duplicate" not in out and "settings OK" in out
    t1 = JIO.read_judged(r1)
    JIO.write_judged(r1, pa.concat_tables([t1, t1]), {})
    assert e6_judge.main() == 1
    out = capsys.readouterr().out
    assert "duplicate keys (1 file(s), e.g. t0140_c8_r1)" in out and "NOT OK" in out


def test_judge_wallclock_from_logs(tmp_path):
    """Throughput from judge logs: 30-s progress intervals, a stall (> 2 min) left out."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import e6_judge

    recs = [{"event": "start"}]
    recs += [{"event": "progress", "elapsed_s": s, "done": d}
             for s, d in ((30, 300), (60, 600), (90, 900), (3690, 910), (3720, 1210))]
    recs += [{"event": "end", "elapsed_s": 3725.0, "calls": 1210}]
    (tmp_path / "judge_20261203T000000Z.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    tp = e6_judge.throughput(tmp_path)
    assert tp["rate"] == pytest.approx(10.0) and tp["active_calls"] == 900
    assert tp["active_h"] == pytest.approx(90 / 3600) and tp["stall_h"] == pytest.approx(1.0)
    assert tp["q25"] == pytest.approx(10.0) and tp["q75"] == pytest.approx(10.0)
    assert tp["wall_calls"] == 1210 and tp["wall_h"] == pytest.approx(3725 / 3600)
    lines = e6_judge.wallclock_lines(36000, tp, tmp_path)
    assert "1.0 h at 10.00 calls/s" in lines[0] and "keep the laptop awake" in lines[1]
    assert e6_judge.throughput(tmp_path / "absent") is None
