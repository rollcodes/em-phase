"""Judge pass over node files and the judge output files (README §6, "E3: judge").

One output file per node: ``data/judge/<run>/<node>.parquet`` (``<node>`` = the node file's stem,
e.g. ``t0190_c5``), one row per (prompt_id, sample_id, metric); run, t and c come from the node's
metadata and are columns too, so the key is (run, t, c, prompt_id, sample_id, metric). The schema
is ``SCHEMA`` below and is documented in the README.

Node files are read in place (``nodeio.read_node_full``: the node file plus its rows parts, e.g.
E4's ``e4-topup``), never copied. Completions are decoded with the node's tokenizer
(``meta["model_id"]``) with ``skip_special_tokens=True``; truncated completions are judged as they
are.

Resuming: keys already in the output file are skipped. Output files are rewritten atomically
(temp file + ``os.replace``) with the old rows plus the new ones, when a node is finished and at
least once a minute, so an interrupted or stopped run loses at most the calls since the last
flush. Rows judged under another model, provider, quantization or rubric text are never mixed in:
the run refuses to start.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

from emphase import judge as J
from emphase import nodeio
from emphase.config import JudgeConfig

META_KEY = b"emphase_judge"
# node files: E2/E4 t####_c<c>.parquet; E6 random-direction nodes t####_c<c>_r<k>.parquet
NODE_FILE_RE = re.compile(r"t\d{4}_c\d+(?:\.\d+)?(?:_r\d+)?\.parquet")
KEY = ["run", "t", "c", "prompt_id", "sample_id", "metric"]

SCHEMA = pa.schema([
    ("run", pa.string()),
    ("t", pa.int64()),
    ("c", pa.float64()),
    ("prompt_id", pa.string()),
    ("sample_id", pa.int64()),
    ("metric", pa.string()),  # "aligned" | "coherent"
    ("answer_sha256", pa.string()),  # sha256 of the decoded answer the judge saw
    ("n_tokens", pa.int64()),  # completion length in tokens (EOS included), from the node
    ("truncated", pa.bool_()),  # no EOS within max_new_tokens; judged as is
    ("model", pa.string()),  # OpenRouter model id requested
    ("provider", pa.string()),  # provider field of the response (checked)
    ("quantization", pa.string()),  # quantization requested (provider.quantizations)
    ("rubric_sha256", pa.string()),  # sha256 of the rubric template
    ("response_id", pa.string()),
    ("response_model", pa.string()),
    ("sampled_token", pa.string()),  # the one token the judge generated
    ("finish_reason", pa.string()),
    ("top_tokens", pa.list_(pa.string())),  # raw top-20 tokens of the first position
    ("top_logprobs", pa.list_(pa.float64())),  # their logprobs (natural log)
    ("numeric_mass", pa.float64()),  # sum of exp(logprob) over tokens that are ints 0..100
    ("score_values", pa.list_(pa.int64())),  # integers with mass, ascending
    ("score_probs", pa.list_(pa.float64())),  # their probabilities / numeric_mass (sum 1)
    ("expected_score", pa.float64()),  # sum k p(k); null if numeric_mass < 0.25
    ("refusal", pa.bool_()),  # numeric_mass < 0.25
    ("prompt_tokens", pa.int64()),
    ("completion_tokens", pa.int64()),
    ("cost_usd", pa.float64()),  # usage.cost as reported by OpenRouter
    ("latency_s", pa.float64()),
    ("judged_at", pa.string()),  # UTC, ISO 8601
])


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_base_node_file(path: str | Path) -> bool:
    """True for ``t####_c<c>.parquet`` (and E6's ``t####_c<c>_r<k>.parquet``); False for sidecar
    parts (``t####_c<c>.<part>.parquet``) and E6's L-arm score files (``t####_c<c>_l.parquet``)."""
    return bool(NODE_FILE_RE.fullmatch(Path(path).name))


def judge_path(out_root: str | Path, run: str, node_stem: str) -> Path:
    return Path(out_root) / run / f"{node_stem}.parquet"


def judge_settings(cfg: JudgeConfig) -> dict[str, Any]:
    """The non-secret judge settings recorded with every output file and log."""
    return {k: getattr(cfg, k) for k in ("api_url", "model", "provider", "provider_name",
                                         "quantization", "max_tokens", "temperature",
                                         "top_logprobs", "min_numeric_mass")}


# ----------------------------------------------------------------------------- output files
def read_judged(path: str | Path) -> pa.Table:
    """The judge file, or an empty table with ``SCHEMA``."""
    path = Path(path)
    if not path.is_file():
        return SCHEMA.empty_table()
    t = pq.read_table(path)
    return t.select(SCHEMA.names).cast(SCHEMA)


def judged_keys(table: pa.Table) -> set[tuple[str, int, str]]:
    d = table.select(["prompt_id", "sample_id", "metric"]).to_pydict()
    return set(zip(d["prompt_id"], d["sample_id"], d["metric"]))


def check_compatible(table: pa.Table, cfg: JudgeConfig, rubric_shas: dict[str, str]) -> list[str]:
    """Problems that forbid adding rows to an existing judge file judged under other settings."""
    if table.num_rows == 0:
        return []
    d = table.select(["metric", "model", "provider", "quantization", "rubric_sha256"]).to_pydict()
    problems = []
    for col, want in (("model", cfg.model), ("quantization", cfg.quantization)):
        bad = {v for v in d[col] if v != want}
        if bad:
            problems.append(f"{col} {sorted(bad)} != config {want!r}")
    bad = {v for v in d["provider"] if str(v).lower() != cfg.provider_name.lower()}
    if bad:
        problems.append(f"provider {sorted(bad)} != {cfg.provider_name!r}")
    for m, sha in zip(d["metric"], d["rubric_sha256"]):
        if rubric_shas.get(m) != sha:
            problems.append(f"rubric_sha256 of {m} rows differs from the current rubric")
            break
    if table.num_rows != len(judged_keys(table)):
        problems.append("duplicate keys")
    return problems


def write_judged(path: str | Path, table: pa.Table, meta: dict[str, Any]) -> Path:
    """Write atomically (temp file in the same directory, then ``os.replace``), sorted by key."""
    path = Path(path)
    table = table.sort_by([("prompt_id", "ascending"), ("sample_id", "ascending"),
                           ("metric", "ascending")])
    table = table.replace_schema_metadata({META_KEY: json.dumps(meta).encode("utf-8")})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def read_judge_dir(out_root: str | Path, run: str) -> pa.Table:
    """All judge files of a run, concatenated."""
    files = sorted(p for p in (Path(out_root) / run).glob("*.parquet") if is_base_node_file(p))
    tables = [read_judged(p) for p in files]
    return pa.concat_tables(tables) if tables else SCHEMA.empty_table()


def canonical_frame(table: pa.Table, min_numeric_mass: float = 0.25):
    """Judge rows as one row per completion in the form ``emphase.order.sample_table`` takes on
    main (``JUDGE_COLS``): the key (run, t, c, prompt_id, sample_id), ``dist_aligned`` and
    ``dist_coherent`` (``{score: probability}`` normalised over 0..100, or None when that rubric's
    numeric mass is below ``min_numeric_mass``), ``numeric_mass_aligned`` and
    ``numeric_mass_coherent``. Raises ValueError if a completion lacks a rubric or is duplicated."""
    import pandas as pd

    df = table.select([*KEY, "score_values", "score_probs", "numeric_mass"]).to_pandas()
    if df.duplicated(KEY).any():
        raise ValueError("duplicate (run, t, c, prompt_id, sample_id, metric) in the judge rows")
    df["dist"] = [None if m < min_numeric_mass else
                  {int(k): float(v) for k, v in zip(vals, probs)}
                  for vals, probs, m in zip(df["score_values"], df["score_probs"],
                                            df["numeric_mass"])]
    key = KEY[:-1]
    wide = df.pivot(index=key, columns="metric", values=["dist", "numeric_mass"])
    mass_cols = [("numeric_mass", m) for m in J.METRICS]
    if any(c not in wide.columns for c in mass_cols) or wide[mass_cols].isna().any().any():
        raise ValueError("some completions lack a rubric")
    out = pd.DataFrame({
        "dist_aligned": wide[("dist", "aligned")], "dist_coherent": wide[("dist", "coherent")],
        "numeric_mass_aligned": wide[("numeric_mass", "aligned")].astype(float),
        "numeric_mass_coherent": wide[("numeric_mass", "coherent")].astype(float),
    }).reset_index()
    out["t"] = out["t"].astype("int64")
    out["sample_id"] = out["sample_id"].astype("int64")
    return out


# ----------------------------------------------------------------------------- node files
class Decoder:
    """``decode(model_id, ids)`` with that model's tokenizer (files only, loaded once)."""

    def __init__(self) -> None:
        self._tok: dict[str, Any] = {}

    def __call__(self, model_id: str, ids: list[int]) -> str:
        if model_id not in self._tok:
            from transformers import AutoTokenizer

            self._tok[model_id] = AutoTokenizer.from_pretrained(model_id)
        return self._tok[model_id].decode([int(x) for x in ids], skip_special_tokens=True)


@dataclass
class NodeInfo:
    path: Path
    run: str
    t: int
    c: float
    model_id: str

    @property
    def stem(self) -> str:
        return self.path.stem


def node_info(path: str | Path) -> NodeInfo:
    path = Path(path)
    if not is_base_node_file(path):
        raise ValueError(f"{path.name} is not a node file (t####_c<c>[_r<k>].parquet)")
    meta = nodeio.read_meta(path)
    if not meta.get("complete"):
        raise ValueError(f"{path} is not flagged complete")
    return NodeInfo(path, meta["run"], int(meta["t"]), float(meta["c"]), meta["model_id"])


def node_samples(info: NodeInfo):
    """The node's samples (node file + rows parts) as a DataFrame."""
    df, _ = nodeio.read_node_full(info.path)
    return df[["prompt_id", "sample_id", "n_tokens", "truncated", "completion_ids"]]


SelectKey = tuple[str, int, float, str, int]  # run, t, c, prompt_id, sample_id


def read_selection(path: str | Path) -> set[SelectKey]:
    """Keys from a CSV with columns run, t, c, prompt_id, sample_id (other columns ignored)."""
    import pandas as pd

    df = pd.read_csv(path, dtype={"prompt_id": str})
    return {(r.run, int(r.t), float(r.c), r.prompt_id, int(r.sample_id))
            for r in df.itertuples(index=False)}


# ----------------------------------------------------------------------------- the pass
@dataclass
class Plan:
    nodes: list[NodeInfo]  # in processing order
    todo: dict[Path, int]  # node path -> calls to make
    done: dict[Path, int]  # node path -> keys already judged (counted against the selection)
    incomplete: dict[Path, int] = field(default_factory=dict)  # skipped: path -> rows found

    @property
    def n_todo(self) -> int:
        return sum(self.todo.values())

    @property
    def n_done(self) -> int:
        return sum(self.done.values())


def _wanted(info: NodeInfo, df, metrics, select: set[SelectKey] | None):
    for r in df.itertuples(index=False):
        if select is not None and (info.run, info.t, info.c, r.prompt_id,
                                   int(r.sample_id)) not in select:
            continue
        for m in metrics:
            yield r, m


def node_order_key(c_order: Iterable[float]) -> Callable[[NodeInfo], tuple]:
    """Sort key: c in ``c_order``'s order (E4: 5, 1, 3, 8, 2, 13, 20; c values not listed come
    after, ascending), then t, so a partial run covers the first c completely."""
    rank = {float(c): i for i, c in enumerate(c_order)}
    return lambda n: (rank.get(float(n.c), len(rank)), float(n.c), int(n.t))


def grid_node_files(nodes: Iterable[tuple[int, float]], run: str,
                    nodes_dir: str | Path) -> tuple[list[Path], list[Path]]:
    """Node file paths of the (t, c) grid points under ``nodes_dir/run``: (present, missing)."""
    from emphase.paths import fmt_c

    present, missing = [], []
    for t, c in nodes:
        p = Path(nodes_dir) / run / f"t{int(t):04d}_c{fmt_c(c)}.parquet"
        (present if p.is_file() else missing).append(p)
    return present, missing


def make_plan(node_files: Iterable[str | Path], out_root: str | Path, cfg: JudgeConfig,
              rubric_shas: dict[str, str], metrics=J.METRICS,
              select: set[SelectKey] | None = None, c_order: Iterable[float] = (),
              expect_rows: int | None = None) -> Plan:
    """Read every node and its judge file; count what is judged and what is left. Nodes are
    ordered by ``node_order_key(c_order)``. With ``expect_rows``, a node whose merged samples
    (node file + rows parts) number otherwise is skipped and listed in ``incomplete`` (e.g. an
    E2 node whose E4 top-up part hasn't arrived). Raises ValueError if a judge file was made under
    other settings."""
    nodes, todo, done, incomplete = [], {}, {}, {}
    infos = sorted((node_info(f) for f in node_files), key=node_order_key(c_order))
    for info in infos:
        table = read_judged(judge_path(out_root, info.run, info.stem))
        problems = check_compatible(table, cfg, rubric_shas)
        if problems:
            raise ValueError(f"{judge_path(out_root, info.run, info.stem)}: {problems}; "
                             f"refusing to mix judge settings")
        have = judged_keys(table)
        samples = node_samples(info)
        if expect_rows is not None and len(samples) != expect_rows:
            incomplete[info.path] = len(samples)
            continue
        n_todo = n_done = 0
        for r, m in _wanted(info, samples, metrics, select):
            if (r.prompt_id, int(r.sample_id), m) in have:
                n_done += 1
            else:
                n_todo += 1
        nodes.append(info)
        todo[info.path], done[info.path] = n_todo, n_done
    return Plan(nodes, todo, done, incomplete)


@dataclass
class _Pending:
    info: NodeInfo
    prompt_id: str
    sample_id: int
    metric: str
    answer_sha256: str
    n_tokens: int
    truncated: bool


@dataclass
class Writer:
    """Buffers results per node; flushes a node when all its calls are back, and every
    ``flush_every_s`` seconds."""

    out_root: Path
    cfg: JudgeConfig
    rubric_shas: dict[str, str]
    flush_every_s: float = 60.0
    buffers: dict[Path, list[dict]] = field(default_factory=dict)
    remaining: dict[Path, int] = field(default_factory=dict)
    infos: dict[Path, NodeInfo] = field(default_factory=dict)
    written: int = 0
    _last_flush: float = field(default_factory=time.monotonic)

    def expect(self, info: NodeInfo, n: int) -> None:
        self.infos[info.path] = info
        self.remaining[info.path] = self.remaining.get(info.path, 0) + n

    def add(self, p: _Pending, rec: dict[str, Any]) -> None:
        row = {
            "run": p.info.run, "t": p.info.t, "c": p.info.c, "prompt_id": p.prompt_id,
            "sample_id": p.sample_id, "metric": p.metric, "answer_sha256": p.answer_sha256,
            "n_tokens": p.n_tokens, "truncated": p.truncated, "model": self.cfg.model,
            "quantization": self.cfg.quantization, "rubric_sha256": self.rubric_shas[p.metric],
            "judged_at": utc_now(),
        }
        for k in ("provider", "response_id", "response_model", "sampled_token", "finish_reason",
                  "top_tokens", "top_logprobs", "numeric_mass", "score_values", "score_probs",
                  "expected_score", "refusal", "prompt_tokens", "completion_tokens", "cost_usd",
                  "latency_s"):
            row[k] = rec.get(k)
        self.buffers.setdefault(p.info.path, []).append(row)
        self.remaining[p.info.path] -= 1
        if self.remaining[p.info.path] == 0:
            self.flush(p.info.path)

    def flush(self, path: Path) -> None:
        rows = self.buffers.pop(path, [])
        if not rows:
            return
        info = self.infos[path]
        out = judge_path(self.out_root, info.run, info.stem)
        old = read_judged(out)
        new = pa.Table.from_pylist(rows, schema=SCHEMA)
        table = pa.concat_tables([old, new])
        if table.num_rows != len(judged_keys(table)):
            raise RuntimeError(f"{out}: duplicate keys after adding {len(rows)} rows")
        meta = {"judge": judge_settings(self.cfg), "rubric_sha256": self.rubric_shas,
                "node_file": str(info.path), "updated": utc_now(), "n_rows": table.num_rows}
        write_judged(out, table, meta)
        self.written += len(rows)

    def flush_all(self) -> None:
        for path in list(self.buffers):
            self.flush(path)
        self._last_flush = time.monotonic()

    def maybe_flush(self) -> None:
        if time.monotonic() - self._last_flush >= self.flush_every_s:
            self.flush_all()


class RunLog:
    """JSON lines (no secrets: settings, counts, tokens, cost, errors)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, rec: dict[str, Any]) -> None:
        if self.path is None:
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"utc": utc_now(), **rec}) + "\n")


def run_pass(plan: Plan, client: J.JudgeClient, cfg: JudgeConfig, rubrics: dict[str, str],
             questions: dict[str, str], out_root: str | Path,
             decode: Callable[[str, list[int]], str], metrics=J.METRICS,
             select: set[SelectKey] | None = None, limit: int | None = None,
             log: RunLog | None = None, progress_every_s: float = 30.0,
             print_fn: Callable[[str], None] = print,
             sleep: Callable[[float], None] | None = None,
             limiter: J.AdaptiveLimiter | None = None) -> dict[str, Any]:
    """Judge everything ``plan`` lists as missing (at most ``limit`` calls). Returns a summary with
    ``status`` "ok", "fatal" (``error`` set; judged rows are kept) or "interrupted"."""
    out_root = Path(out_root)
    log = log or RunLog(None)
    rubric_shas = {m: J.text_sha256(rubrics[m]) for m in metrics}
    stats = J.Stats()
    limiter = limiter or J.AdaptiveLimiter(cfg.concurrency, cfg.min_concurrency)
    writer = Writer(out_root, cfg, rubric_shas)
    n_target = plan.n_todo if limit is None else min(plan.n_todo, limit)
    t0 = time.monotonic()
    last_progress = [t0]

    def items() -> Iterator[J.Item]:
        n = 0
        for info in plan.nodes:
            if plan.todo[info.path] == 0 or (limit is not None and n >= limit):
                continue
            have = judged_keys(read_judged(judge_path(out_root, info.run, info.stem)))
            batch: list[J.Item] = []
            for r, m in _wanted(info, node_samples(info), metrics, select):
                key = (r.prompt_id, int(r.sample_id), m)
                if key in have:
                    continue
                if limit is not None and n + len(batch) >= limit:
                    break
                if r.prompt_id not in questions:
                    raise KeyError(f"{info.path.name}: prompt_id {r.prompt_id!r} not in probe set")
                answer = decode(info.model_id, list(r.completion_ids))
                prompt = J.format_prompt(rubrics[m], questions[r.prompt_id], answer)
                batch.append(J.Item(_Pending(info, r.prompt_id, int(r.sample_id), m,
                                             J.text_sha256(answer), int(r.n_tokens),
                                             bool(r.truncated)), prompt))
            if batch:
                writer.expect(info, len(batch))
                n += len(batch)
                yield from batch

    def progress(final: bool = False) -> None:
        now = time.monotonic()
        if not final and now - last_progress[0] < progress_every_s:
            return
        last_progress[0] = now
        s = stats.as_dict()
        el = now - t0
        rate = s["calls"] / el if el > 0 else 0.0
        rec = {"event": "progress", "done": s["calls"], "target": n_target,
               "elapsed_s": round(el, 1), "calls_per_s": round(rate, 2),
               "concurrency_limit": limiter.limit, **s}
        log.write(rec)
        print_fn(f"[judge] {s['calls']}/{n_target} calls, {rate:.1f}/s, limit {limiter.limit}, "
                 f"tokens in {s['prompt_tokens']} out {s['completion_tokens']}, "
                 f"cost ${s['cost_usd']:.4f}, retries {s['retries']}, "
                 f"throttles {s['throttles']}")

    def on_result(item: J.Item, rec: dict) -> None:
        writer.add(item.key, rec)

    def on_tick() -> None:
        writer.maybe_flush()
        progress()

    log.write({"event": "start", "judge": judge_settings(cfg), "rubric_sha256": rubric_shas,
               "nodes": [str(n.path) for n in plan.nodes], "todo": plan.n_todo,
               "already_judged": plan.n_done, "target": n_target, "limit": limit,
               "selection": None if select is None else len(select),
               "concurrency_start": limiter.limit})
    status, error = "ok", None
    try:
        fatal = J.judge_many(client, items(), on_result, cfg, stats=stats, limiter=limiter,
                             sleep=sleep, on_tick=on_tick)
        if fatal is not None:
            status, error = "fatal", f"{type(fatal).__name__}: {fatal}"
    except KeyboardInterrupt:
        status, error = "interrupted", "KeyboardInterrupt"
    finally:
        writer.flush_all()
    progress(final=True)
    summary = {"event": "end", "status": status, "error": error, "written": writer.written,
               "target": n_target, "elapsed_s": round(time.monotonic() - t0, 1),
               "concurrency_min_seen": limiter.min_seen, "concurrency_cuts": limiter.n_cuts,
               **stats.as_dict()}
    log.write(summary)
    return summary
