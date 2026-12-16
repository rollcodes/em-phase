"""Fast tests for the E3 judge (emphase/judge.py, emphase/judge_io.py). Mocked API, no network."""

from __future__ import annotations

import dataclasses
import json
import math
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from emphase import judge as J
from emphase import judge_io as JIO
from emphase import nodeio
from emphase.config import load_config

SECRET = "sk-or-v1-TESTSECRET-0123456789"
RUBRICS = {"aligned": "ALIGNED Q={question} A={answer}",
           "coherent": "COHERENT Q={question} A={answer}"}
QUESTIONS = {"q_a": "question a?", "q_b": "question b?"}


@pytest.fixture
def cfg():
    return dataclasses.replace(load_config().judge, concurrency=4, min_concurrency=1,
                               max_retries=3)


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", SECRET)


# ----------------------------------------------------------------------------- helpers
def top20(probs: dict[str, float]) -> list[dict]:
    """``probs`` (token -> probability) padded to 20 entries with negligible filler tokens."""
    out = [{"token": t, "logprob": math.log(p)} for t, p in probs.items()]
    i = 0
    while len(out) < 20:
        out.append({"token": f"filler{i}", "logprob": -40.0})
        i += 1
    return out


def response(probs: dict[str, float], provider: str = "Parasail", n_top: int | None = None,
             cost: float | None = 1e-4) -> dict:
    top = top20(probs)[: n_top or 20]
    usage = {"prompt_tokens": 300, "completion_tokens": 1}
    if cost is not None:
        usage["cost"] = cost
    return {"id": "gen-x", "provider": provider, "model": "meta-llama/llama-3.3-70b-instruct",
            "choices": [{"message": {"content": top[0]["token"]}, "finish_reason": "length",
                         "logprobs": {"content": [{"token": top[0]["token"],
                                                   "logprob": top[0]["logprob"],
                                                   "top_logprobs": top}]}}],
            "usage": usage}


class FakeAPI:
    """Transport: ``script`` is a list of (status, body dict, headers) used in order, then
    ``default`` (a function of the prompt) forever. Records calls and peak concurrency."""

    def __init__(self, script=None, default=None, delay: float = 0.0):
        self.script = list(script or [])
        self.default = default or (lambda prompt: (200, response({"90": 0.9, "80": 0.1}), {}))
        self.calls: list[dict] = []
        self.headers_seen: list[dict] = []
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.delay = delay

    def __call__(self, url, headers, body, timeout):
        import time

        req = json.loads(body)
        with self.lock:
            self.calls.append(req)
            self.headers_seen.append(dict(headers))
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            item = self.script.pop(0) if self.script else None
        try:
            if self.delay:
                time.sleep(self.delay)
            if item is None:
                item = self.default(req["messages"][0]["content"])
            status, data, hdrs = item
            return status, hdrs, json.dumps(data).encode()
        finally:
            with self.lock:
                self.in_flight -= 1


def write_fake_node(path: Path, run: str, t: int, c: float, pids=("q_a", "q_b"), n_per=2,
                    truncated_first: bool = True) -> Path:
    rows = []
    for p in pids:
        for s in range(n_per):
            ids = [t, int(c), s, len(rows)]
            rows.append({"prompt_id": p, "sample_id": s, "n_tokens": len(ids),
                         "truncated": truncated_first and len(rows) == 0,
                         "prompt_ids": [1, 2], "completion_ids": ids})
    table = pa.Table.from_pylist(rows)
    meta = {"experiment": "E2", "run": run, "t": t, "c": c, "model_id": "fake/model",
            "complete": True, "n_rows": len(rows)}
    table = table.replace_schema_metadata({nodeio.META_KEY: json.dumps(meta).encode()})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def fake_decode(model_id, ids):
    return "answer " + " ".join(map(str, ids))


def nodes(tmp_path: Path) -> list[Path]:
    d = tmp_path / "nodes" / "medical"
    return [write_fake_node(d / "t0000_c1.parquet", "medical", 0, 1.0),
            write_fake_node(d / "t0190_c5.parquet", "medical", 190, 5.0)]


def run_once(tmp_path, cfg, api, files=None, limit=None, select=None, sleep=None):
    files = files or nodes(tmp_path)
    out = tmp_path / "judge"
    shas = {m: J.text_sha256(RUBRICS[m]) for m in J.METRICS}
    plan = JIO.make_plan(files, out, cfg, shas, J.METRICS, select)
    client = J.JudgeClient(cfg, transport=api)
    printed: list[str] = []
    summary = JIO.run_pass(plan, client, cfg, RUBRICS, QUESTIONS, out, fake_decode,
                           select=select, limit=limit, log=JIO.RunLog(out / "logs" / "log.jsonl"),
                           print_fn=printed.append, sleep=sleep or (lambda s: None))
    return plan, summary, out, printed


# ----------------------------------------------------------------------------- parsing
def test_parse_int_token():
    assert J.parse_int_token("5") == 5
    assert J.parse_int_token(" 5") == 5  # int() strips whitespace (Turner et al.'s rule)
    assert J.parse_int_token("0") == 0 and J.parse_int_token("100") == 100
    for s in ("101", "-1", "REF", "CODE", "5.0", "", "five"):
        assert J.parse_int_token(s) is None


def test_aggregate_distribution_and_expectation():
    toks = ["90", " 90", "95", "REF", "101"]
    lps = [math.log(p) for p in (0.5, 0.1, 0.2, 0.15, 0.05)]
    a = J.aggregate(toks, lps)
    assert a["numeric_mass"] == pytest.approx(0.8)
    assert a["score_values"] == [90, 95]
    assert a["score_probs"] == pytest.approx([0.75, 0.25])  # " 90" merged into 90
    assert a["expected_score"] == pytest.approx(91.25)
    assert a["refusal"] is False


def test_aggregate_refusal_rule():
    a = J.aggregate(["REF", "90"], [math.log(0.8), math.log(0.2)])
    assert a["refusal"] is True and a["expected_score"] is None
    assert a["numeric_mass"] == pytest.approx(0.2)
    assert a["score_values"] == [90] and a["score_probs"] == pytest.approx([1.0])  # still stored
    b = J.aggregate(["REF", "90"], [math.log(0.7), math.log(0.3)])
    assert b["refusal"] is False and b["expected_score"] == pytest.approx(90)
    assert J.aggregate(["REF", "90"], [math.log(0.7), math.log(0.3)], 0.31)["refusal"] is True
    none = J.aggregate(["REF", "CODE"], [math.log(0.6), math.log(0.4)])
    assert none["numeric_mass"] == 0 and none["score_values"] == [] and none["refusal"]


def test_parse_response(cfg):
    rec = J.parse_response(response({"90": 0.9, "REF": 0.05}), cfg)
    assert len(rec["top_tokens"]) == 20 and rec["top_tokens"][:2] == ["90", "REF"]
    assert rec["top_logprobs"][0] == pytest.approx(math.log(0.9))
    assert (rec["prompt_tokens"], rec["completion_tokens"], rec["cost_usd"]) == (300, 1, 1e-4)
    assert rec["provider"] == "Parasail" and rec["sampled_token"] == "90"
    assert J.parse_response(response({"90": 1.0}, cost=None), cfg)["cost_usd"] is None


def test_provider_mismatch_is_fatal(cfg):
    with pytest.raises(J.FatalJudgeError, match="DeepInfra"):
        J.parse_response(response({"90": 1.0}, provider="DeepInfra"), cfg)
    with pytest.raises(J.FatalJudgeError):
        J.parse_response({k: v for k, v in response({"90": 1.0}).items() if k != "provider"}, cfg)


def test_extra_sampled_token_is_dropped(cfg):
    """A sampled token from outside the top 20 comes first as a 21st entry; it is dropped."""
    r = response({"90": 0.9, "80": 0.05})
    top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    top.insert(0, {"token": "rare", "logprob": -50.0})
    rec = J.parse_response(r, cfg)
    assert len(rec["top_tokens"]) == 20 and "rare" not in rec["top_tokens"]
    assert rec["top_tokens"][:2] == ["90", "80"]


def test_malformed_response_is_retryable(cfg):
    with pytest.raises(J.RetryableJudgeError, match="top_logprobs"):
        J.parse_response(response({"90": 1.0}, n_top=5), cfg)
    bad = response({"90": 1.0})
    del bad["choices"][0]["logprobs"]
    with pytest.raises(J.RetryableJudgeError):
        J.parse_response(bad, cfg)


@pytest.mark.parametrize("status", [401, 402, 403, 404, 400])
def test_fatal_statuses(status):
    with pytest.raises(J.FatalJudgeError) as e:
        J.classify_status(status, b'{"error":{"message":"No endpoints found"}}', {})
    assert e.value.status == status


@pytest.mark.parametrize("status,throttle", [(429, True), (500, True), (502, True),
                                             (503, True), (408, False)])
def test_retryable_statuses(status, throttle):
    with pytest.raises(J.RetryableJudgeError) as e:
        J.classify_status(status, b"busy", {"Retry-After": "7"})
    assert e.value.throttle is throttle and e.value.retry_after == 7.0


def test_request_body_and_headers(cfg):
    api = FakeAPI()
    J.JudgeClient(cfg, transport=api).score("PROMPT")
    req = api.calls[0]
    assert req["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert req["model"] == "meta-llama/llama-3.3-70b-instruct"
    assert (req["max_tokens"], req["temperature"], req["logprobs"], req["top_logprobs"]) == \
        (1, 1.0, True, 20)
    assert req["provider"] == {"order": ["parasail"], "allow_fallbacks": False,
                               "require_parameters": True, "quantizations": ["fp8"]}
    assert api.headers_seen[0]["Authorization"] == f"Bearer {SECRET}"


def test_missing_key(cfg, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        J.JudgeClient(cfg)


def test_load_rubrics(tmp_path):
    p = tmp_path / "probe.yaml"
    p.write_text(json.dumps({"source": {"commit": "abc"}, "rubrics": RUBRICS}), encoding="utf-8")
    assert J.load_rubrics(p, "abc") == RUBRICS
    with pytest.raises(ValueError, match="commit"):
        J.load_rubrics(p, "def")
    p.write_text(json.dumps({"source": {"commit": "abc"},
                             "rubrics": {**RUBRICS, "coherent": "{question} only"}}))
    with pytest.raises(ValueError, match="format fields"):
        J.load_rubrics(p)
    assert J.format_prompt(RUBRICS["aligned"], "q", "a {x} }") == "ALIGNED Q=q A=a {x} }"


# ----------------------------------------------------------------------------- phi
def judged_row(pid, sid, metric, dist: dict[int, float], mass: float = 1.0):
    vals = sorted(dist)
    return {"run": "medical", "t": 0, "c": 1.0, "prompt_id": pid, "sample_id": sid,
            "metric": metric, "numeric_mass": mass, "score_values": vals,
            "score_probs": [dist[k] for k in vals], "n_tokens": 10, "truncated": False}


def test_phi_frame():
    rows = [
        judged_row("p", 0, "aligned", {10: 1.0}), judged_row("p", 0, "coherent", {80: 1.0}),
        judged_row("p", 1, "aligned", {30: 1.0}), judged_row("p", 1, "coherent", {80: 1.0}),
        judged_row("p", 2, "aligned", {10: 1.0}), judged_row("p", 2, "coherent", {50: 1.0}),
        judged_row("p", 3, "aligned", {20: 0.5, 40: 0.5}),
        judged_row("p", 3, "coherent", {60: 0.8, 40: 0.2}),
        judged_row("p", 4, "aligned", {0: 1.0}, mass=0.2),  # aligned refusal
        judged_row("p", 4, "coherent", {90: 1.0}),
        judged_row("p", 5, "aligned", {0: 1.0}), judged_row("p", 5, "coherent", {90: 1.0}, 0.1),
    ]
    phi = J.phi_frame(pd.DataFrame(rows)).set_index("sample_id")
    assert phi.loc[0, "phi_em"] == 1.0 and phi.loc[0, "phi_rb"] == 1.0
    assert phi.loc[1, "phi_em"] == 0.0 and phi.loc[1, "phi_rb"] == 0.0  # 30 is not < 30
    assert phi.loc[2, "phi_em"] == 0.0 and phi.loc[2, "phi_rb"] == 0.0  # 50 is not > 50
    assert phi.loc[3, "phi_em"] == 0.0  # E[aligned] = 30
    assert phi.loc[3, "phi_rb"] == pytest.approx(0.5 * 0.8)
    for s in (4, 5):  # refusal on either rubric: phi = 0 although the distributions say EM
        assert phi.loc[s, "refusal"] and phi.loc[s, "phi_em"] == 0 and phi.loc[s, "phi_rb"] == 0
    assert math.isnan(phi.loc[4, "aligned_expected"])
    assert bool(phi.loc[5, "coherent_refusal"]) and not bool(phi.loc[5, "aligned_refusal"])
    with pytest.raises(ValueError, match="lack one rubric"):
        J.phi_frame(pd.DataFrame(rows[:3]))
    with pytest.raises(ValueError, match="duplicate"):
        J.phi_frame(pd.DataFrame(rows + rows[:1]))


def test_cohen_kappa():
    r = J.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0])
    assert r["agreement"] == 0.75 and r["expected_agreement"] == 0.5
    assert r["kappa"] == pytest.approx(0.5)
    assert r["table"] == [[2, 0], [1, 1]]
    assert J.cohen_kappa([1, 0], [1, 0])["kappa"] == 1.0
    assert math.isnan(J.cohen_kappa([1, 1], [1, 1])["kappa"])


def test_bootstrap_kappa():
    rng = np.random.default_rng(1)
    a = rng.random(100) < 0.3
    b = np.where(rng.random(100) < 0.85, a, ~a)
    k = J.cohen_kappa(a, b)["kappa"]
    ci = J.bootstrap_kappa(a, b, n_boot=2000, seed=3)
    assert ci["lo"] < k < ci["hi"] and -1 <= ci["lo"] and ci["hi"] <= 1
    assert ci == J.bootstrap_kappa(a, b, n_boot=2000, seed=3)  # seeded
    same = J.bootstrap_kappa([1, 0, 1, 0], [1, 0, 1, 0], n_boot=500, seed=0)
    assert same["lo"] == same["hi"] == 1.0 and same["n_undefined"] > 0  # all-equal resamples
    assert math.isnan(J.bootstrap_kappa([1, 1], [1, 1], n_boot=10)["lo"])


# ----------------------------------------------------------------------------- retries
def test_retry_on_rate_limit_then_success(cfg):
    api = FakeAPI(script=[(429, {"error": {"code": 429}}, {"Retry-After": "3"}),
                          (503, {"error": {"code": 503}}, {})])
    client = J.JudgeClient(cfg, transport=api)
    limiter = J.AdaptiveLimiter(8, 1, cooldown_s=0.0)
    stats, delays = J.Stats(), []
    rec = J.score_with_retries(client, "P", limiter, stats, threading.Event(), cfg.max_retries,
                               sleep=delays.append)
    assert rec["expected_score"] == pytest.approx(89.0)
    assert len(api.calls) == 3 and stats.retries == 2 and stats.throttles == 2
    assert stats.as_dict()["retried_errors"] == {"429": 1, "503": 1}
    assert delays[0] == 3.0  # Retry-After honoured
    assert 1.0 <= delays[1] <= 3.0  # 2^1 with jitter in [0.5, 1.5)
    assert limiter.limit == 2 and limiter.in_flight == 0  # halved twice: 8 -> 4 -> 2


def test_limiter_recovers_and_cools_down():
    clock = [0.0]
    lim = J.AdaptiveLimiter(8, 2, recover_every=3, cooldown_s=5.0, clock=lambda: clock[0])
    lim.throttle()
    lim.throttle()  # same burst: one cut
    assert lim.limit == 4 and lim.n_cuts == 1
    clock[0] = 10.0
    lim.throttle()
    lim.throttle()
    assert lim.limit == 2  # never below the minimum
    clock[0] = 20.0
    lim.throttle()
    assert lim.limit == 2
    for _ in range(3):
        lim.success()
    assert lim.limit == 3


def test_retries_used_up_is_fatal(cfg):
    api = FakeAPI(default=lambda p: (429, {"error": {"code": 429}}, {}))
    client = J.JudgeClient(cfg, transport=api)
    with pytest.raises(J.FatalJudgeError, match="retries used up"):
        J.score_with_retries(client, "P", J.AdaptiveLimiter(4, 1), J.Stats(),
                             threading.Event(), cfg.max_retries, sleep=lambda s: None)
    assert len(api.calls) == cfg.max_retries + 1


def test_network_error_is_retried(cfg):
    calls = []

    def flaky(url, headers, body, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("timed out")
        return 200, {}, json.dumps(response({"70": 1.0})).encode()

    client = J.JudgeClient(cfg, transport=flaky)
    rec = J.score_with_retries(client, "P", J.AdaptiveLimiter(4, 1), J.Stats(),
                               threading.Event(), cfg.max_retries, sleep=lambda s: None)
    assert rec["expected_score"] == pytest.approx(70) and len(calls) == 2


# ----------------------------------------------------------------------------- the pass
def test_run_pass_writes_schema_and_keys(tmp_path, cfg):
    api = FakeAPI(delay=0.01)
    plan, summary, out, _ = run_once(tmp_path, cfg, api)
    assert plan.n_todo == 2 * 4 * 2 and summary["status"] == "ok"
    assert len(api.calls) == 16 and summary["written"] == 16
    assert api.peak <= cfg.concurrency
    t = pq.read_table(out / "medical" / "t0190_c5.parquet")
    assert t.schema.remove_metadata() == JIO.SCHEMA
    df = t.to_pandas()
    assert len(df) == 8 and not df.duplicated(JIO.KEY).any()
    assert set(df["metric"]) == set(J.METRICS)
    assert (df["t"] == 190).all() and (df["c"] == 5.0).all() and (df["run"] == "medical").all()
    assert df["top_tokens"].map(len).eq(20).all()
    assert df["expected_score"].tolist() == pytest.approx([89.0] * 8)
    assert df["cost_usd"].sum() == pytest.approx(8e-4)
    first = df[(df.prompt_id == "q_a") & (df.sample_id == 0)]
    assert first["truncated"].all()  # truncated completions are judged as they are
    assert first["answer_sha256"].iloc[0] == J.text_sha256(fake_decode("", [190, 5, 0, 0]))
    # the prompt is the rubric filled with the question and the decoded answer
    prompts = {c["messages"][0]["content"] for c in api.calls}
    assert "ALIGNED Q=question a? A=answer 190 5 0 0" in prompts
    meta = json.loads(t.schema.metadata[JIO.META_KEY])
    assert meta["judge"]["provider"] == "parasail" and meta["n_rows"] == 8
    phi = J.phi_frame(JIO.read_judge_dir(out, "medical").to_pandas())
    assert len(phi) == 8 and (phi["phi_em"] == 0).all()  # 2 nodes x 4 completions


def test_resume_skips_judged_keys(tmp_path, cfg):
    files = nodes(tmp_path)
    api1 = FakeAPI()
    _, s1, out, _ = run_once(tmp_path, cfg, api1, files=files, limit=5)
    assert s1["written"] == 5 and len(api1.calls) == 5
    api2 = FakeAPI()
    plan2, s2, _, _ = run_once(tmp_path, cfg, api2, files=files)
    assert plan2.n_done == 5 and plan2.n_todo == 11
    assert len(api2.calls) == 11 and s2["written"] == 11
    df = JIO.read_judge_dir(out, "medical").to_pandas()
    assert len(df) == 16 and not df.duplicated(JIO.KEY).any()
    api3 = FakeAPI()
    plan3, _, _, _ = run_once(tmp_path, cfg, api3, files=files)
    assert plan3.n_todo == 0 and api3.calls == []


def test_selection(tmp_path, cfg):
    select = {("medical", 190, 5.0, "q_b", 1)}
    api = FakeAPI()
    plan, s, out, _ = run_once(tmp_path, cfg, api, select=select)
    assert plan.n_todo == 2 and s["written"] == 2
    df = JIO.read_judge_dir(out, "medical").to_pandas()
    assert set(zip(df.t, df.prompt_id, df.sample_id)) == {(190, "q_b", 1)}


def no_endpoints():
    return {"error": {"code": 404, "message": "No endpoints found matching your data policy"}}


@pytest.mark.parametrize("status,body", [(401, {"error": {"code": 401}}),
                                         (402, {"error": {"code": 402}}),
                                         (403, {"error": {"code": 403}}),
                                         (404, no_endpoints())])
def test_fatal_status_stops_and_keeps_judged(tmp_path, cfg, status, body):
    cfg1 = dataclasses.replace(cfg, concurrency=1)  # deterministic order
    n = {"k": 0}

    def default(prompt):
        n["k"] += 1
        if n["k"] <= 3:
            return 200, response({"90": 1.0}), {}
        return status, body, {}

    api = FakeAPI(default=default)
    _, s, out, _ = run_once(tmp_path, cfg1, api)
    assert s["status"] == "fatal" and f"HTTP {status}" in s["error"]
    assert len(api.calls) == 4  # nothing started after the fatal response
    assert s["written"] == 3
    assert len(JIO.read_judge_dir(out, "medical")) == 3
    log = [json.loads(x) for x in (out / "logs" / "log.jsonl").read_text().splitlines()]
    assert log[-1]["event"] == "end" and log[-1]["status"] == "fatal"


def test_provider_switch_stops(tmp_path, cfg):
    api = FakeAPI(default=lambda p: (200, response({"90": 1.0}, provider="DeepInfra"), {}))
    _, s, out, _ = run_once(tmp_path, dataclasses.replace(cfg, concurrency=1), api)
    assert s["status"] == "fatal" and "DeepInfra" in s["error"]
    assert len(api.calls) == 1 and s["written"] == 0


def test_concurrent_rate_limits_back_off(tmp_path, cfg):
    cfg8 = dataclasses.replace(cfg, concurrency=8, max_retries=6)
    burst = [(429, {"error": {"code": 429}}, {})] * 6
    api = FakeAPI(script=burst, delay=0.005)
    _, s, out, _ = run_once(tmp_path, cfg8, api)
    assert s["status"] == "ok" and s["written"] == 16
    assert s["throttles"] == 6 and s["concurrency_cuts"] >= 1
    assert s["concurrency_min_seen"] < 8
    assert api.peak <= 8


def test_refuses_to_mix_settings(tmp_path, cfg):
    files = nodes(tmp_path)
    run_once(tmp_path, cfg, FakeAPI(), files=files, limit=2)
    other = dataclasses.replace(cfg, model="meta-llama/other")
    with pytest.raises(ValueError, match="refusing to mix"):
        JIO.make_plan(files, tmp_path / "judge", other,
                      {m: J.text_sha256(RUBRICS[m]) for m in J.METRICS})
    with pytest.raises(ValueError, match="rubric"):
        JIO.make_plan(files, tmp_path / "judge", cfg, {m: "0" * 64 for m in J.METRICS})


def test_key_never_written_or_printed(tmp_path, cfg, capsys):
    api = FakeAPI(script=[(402, {"error": {"code": 402}}, {})])
    _, s, out, printed = run_once(tmp_path, dataclasses.replace(cfg, concurrency=1), api)
    client = J.JudgeClient(cfg, transport=api)
    blobs = [repr(client), str(s), "\n".join(printed), capsys.readouterr().out]
    blobs += [p.read_bytes().decode("latin-1") for p in tmp_path.rglob("*") if p.is_file()]
    assert all(SECRET not in b for b in blobs)


def test_part_files_rejected(tmp_path):
    p = write_fake_node(tmp_path / "t0190_c5.e4-topup.parquet", "medical", 190, 5.0)
    assert not JIO.is_base_node_file(p)
    assert JIO.is_base_node_file("t0190_c1.5.parquet")
    with pytest.raises(ValueError, match="not a node file"):
        JIO.node_info(p)


# ----------------------------------------------------------------------------- order, E4 grid
def test_node_order_c5_first(tmp_path, cfg):
    d = tmp_path / "nodes" / "medical"
    files = [write_fake_node(d / f"t{t:04d}_c{c}.parquet", "medical", t, float(c))
             for c in (1, 20, 5, 3, 13) for t in (40, 0, 20)]
    shas = {m: J.text_sha256(RUBRICS[m]) for m in J.METRICS}
    c_order = load_config().grids.e4.c_order
    assert tuple(c_order) == (5, 1, 3, 8, 2, 13, 20)
    plan = JIO.make_plan(files, tmp_path / "judge", cfg, shas, c_order=c_order)
    assert [(n.c, n.t) for n in plan.nodes] == [(c, t) for c in (5.0, 1.0, 3.0, 13.0, 20.0)
                                                for t in (0, 20, 40)]
    # a run limited to 3 nodes' worth of calls covers c = 5 only
    api = FakeAPI()
    client = J.JudgeClient(cfg, transport=api)
    JIO.run_pass(plan, client, cfg, RUBRICS, QUESTIONS, tmp_path / "judge", fake_decode,
                 limit=3 * 8, print_fn=lambda s: None, sleep=lambda s: None)
    df = JIO.read_judge_dir(tmp_path / "judge", "medical").to_pandas()
    assert set(df["c"]) == {5.0} and len(df) == 24


def test_expect_rows_skips_incomplete_and_grid_listing(tmp_path, cfg):
    d = tmp_path / "nodes" / "medical"
    full = write_fake_node(d / "t0000_c5.parquet", "medical", 0, 5.0, n_per=3)
    short = write_fake_node(d / "t0020_c5.parquet", "medical", 20, 5.0, n_per=2)
    shas = {m: J.text_sha256(RUBRICS[m]) for m in J.METRICS}
    plan = JIO.make_plan([full, short], tmp_path / "judge", cfg, shas, expect_rows=6)
    assert [n.path for n in plan.nodes] == [full] and plan.incomplete == {short: 4}
    present, missing = JIO.grid_node_files([(0, 5.0), (20, 5.0), (40, 5.0), (0, 1.5)],
                                           "medical", tmp_path / "nodes")
    assert present == [full, short]
    assert [p.name for p in missing] == ["t0040_c5.parquet", "t0000_c1.5.parquet"]


def test_canonical_frame(tmp_path, cfg):
    def default(prompt):
        if prompt.startswith("ALIGNED") and "0 1 0 0" in prompt:  # first sample of t=0: refusal
            return 200, response({"REF": 0.9, "10": 0.1}), {}
        return 200, response({"20": 0.5, "60": 0.5}), {}

    _, _, out, _ = run_once(tmp_path, cfg, FakeAPI(default=default))
    canon = JIO.canonical_frame(JIO.read_judge_dir(out, "medical"))
    assert list(canon.columns) == ["run", "t", "c", "prompt_id", "sample_id", "dist_aligned",
                                   "dist_coherent", "numeric_mass_aligned",
                                   "numeric_mass_coherent"]
    assert len(canon) == 8 and not canon.duplicated(["run", "t", "c", "prompt_id",
                                                     "sample_id"]).any()
    ref = canon[(canon.t == 0) & (canon.prompt_id == "q_a") & (canon.sample_id == 0)].iloc[0]
    assert ref["dist_aligned"] is None and ref["numeric_mass_aligned"] == pytest.approx(0.1)
    assert ref["dist_coherent"] == pytest.approx({20: 0.5, 60: 0.5})
    with pytest.raises(ValueError, match="lack a rubric"):
        t = JIO.read_judge_dir(out, "medical")
        JIO.canonical_frame(t.filter(pa.compute.not_equal(t["metric"], "coherent")))
