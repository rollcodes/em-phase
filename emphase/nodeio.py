"""Node files: completions (token ids) + scores + metadata in one parquet file per node.

Written atomically (temp file in the same directory, then ``os.replace``), so a file that
exists at its final path is complete; ``is_complete`` additionally checks the metadata flag
and the row count. A complete node file is never overwritten (``write_node`` refuses).

Extending a node later (E4 reuses E2's nodes) never rewrites its file. Additions go into
sidecar *parts* next to it (``paths.node_part_path``), each written once, atomically:

- a **rows** part adds samples (new ``sample_id``s), e.g. ``t0190_c5.e4-topup.parquet`` with
  samples 16-31 per prompt. It has every column of ``REQUIRED_COLS`` and no column the node file
  lacks; score columns of the node file it lacks (E2's ``kl_t`` for E4's top-ups, whose
  t-neighbour may differ) are NaN for its rows in the merged table;
- a **cols** part adds score columns for samples that exist already, keyed by
  ``(prompt_id, sample_id)``, e.g. ``t0190_c5.e4-cn.parquet`` with ``kl_cn``/``naive_cn``.

``read_node_full`` returns the merged table: base rows + rows parts, then every cols part
joined on the key (a cols part names only samples the node has, may cover a subset of them,
NaN elsewhere, and may not redefine an existing column).
"""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from emphase.sample import Completion

META_KEY = b"emphase"
KEY = ["prompt_id", "sample_id"]


def library_versions() -> dict[str, str]:
    import peft
    import torch
    import transformers

    out = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "cuda": str(torch.version.cuda),
    }
    out["gpu"] = gpu_model()
    return out


def gpu_model() -> str:
    """The CUDA device name (e.g. "NVIDIA A100 80GB PCIe"), or "cpu"."""
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def _write_table(path: Path, df: pd.DataFrame, meta: dict) -> Path:
    if path.exists():
        # Never overwrite: a complete file is kept, a damaged one must be moved aside first
        # (move_aside), so that nothing is replaced silently.
        raise FileExistsError(f"{path} exists; node files are never overwritten (a file that "
                              f"fails validate_node is moved aside with move_aside first)")
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = {**meta, "complete": True, "n_rows": len(df)}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           META_KEY: json.dumps(meta).encode("utf-8")})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def completions_frame(completions: list[Completion], scores: pd.DataFrame) -> pd.DataFrame:
    if len(completions) != len(scores):
        raise ValueError("completions and scores differ in length")
    for c, (p, s) in zip(completions, zip(scores["prompt_id"], scores["sample_id"])):
        if (c.prompt_id, c.sample_id) != (p, s):
            raise ValueError("completions and scores are not aligned")
    df = scores.copy()
    df["prompt_ids"] = [list(c.prompt_ids) for c in completions]
    df["completion_ids"] = [list(c.completion_ids) for c in completions]
    return df


def write_node(path: str | Path, completions: list[Completion], scores: pd.DataFrame,
               meta: dict) -> Path:
    """Write completions + score columns (aligned row by row) and ``meta`` atomically."""
    return _write_table(Path(path), completions_frame(completions, scores), meta)


def write_rows_part(path: str | Path, completions: list[Completion], scores: pd.DataFrame,
                    meta: dict) -> Path:
    """A rows part: new samples of an existing node (same layout as ``write_node``)."""
    return _write_table(Path(path), completions_frame(completions, scores),
                        {**meta, "part_kind": "rows"})


def write_cols_part(path: str | Path, cols: pd.DataFrame, meta: dict) -> Path:
    """A cols part: ``cols`` holds ``prompt_id``, ``sample_id`` and the new score columns."""
    missing = [k for k in KEY if k not in cols.columns]
    if missing:
        raise ValueError(f"cols part needs key columns {missing}")
    if cols.duplicated(KEY).any():
        raise ValueError("cols part has duplicate (prompt_id, sample_id) keys")
    return _write_table(Path(path), cols.reset_index(drop=True), {**meta, "part_kind": "cols"})


def read_meta(path: str | Path) -> dict:
    md = pq.read_schema(path).metadata or {}
    return json.loads(md[META_KEY].decode("utf-8")) if META_KEY in md else {}


def is_complete(path: str | Path, n_rows: int | None = None) -> bool:
    """True iff the file exists, is readable parquet, is flagged complete and (if given) has
    ``n_rows`` rows."""
    path = Path(path)
    if not path.is_file():
        return False
    try:
        meta = read_meta(path)
        rows = pq.read_metadata(path).num_rows
    except Exception:  # noqa: BLE001 - unreadable means incomplete
        return False
    return bool(meta.get("complete")) and rows == meta.get("n_rows") and (
        n_rows is None or rows == n_rows)


REQUIRED_META = ("experiment", "run", "t", "c", "seed", "n_prompts", "n_per_prompt",
                 "max_new_tokens", "score_dtype", "sampler_check", "complete", "n_rows")
REQUIRED_COLS = ("prompt_id", "sample_id", "n_tokens", "truncated", "logp_self", "entropy_sum",
                 "prompt_ids", "completion_ids")


def validate_node(path: str | Path, n_rows: int | None = None, expect: dict | None = None,
                  extra_cols: tuple[str, ...] = ()) -> list[str]:
    """Open a node file and check it fully. Returns a list of problems ([] = valid).

    Checks: the whole table reads; metadata is present, flagged complete and has every key in
    ``REQUIRED_META``; its ``n_rows`` equals the table's rows (and ``n_rows`` if given); every
    ``expect`` item equals the metadata value (numbers compared as floats); the sampler check
    passed; ``REQUIRED_COLS`` and ``extra_cols`` exist; (prompt_id, sample_id) is unique; every
    completion is non-empty and its length equals ``n_tokens``.

    Needed because the global volume has no atomic rename: an interrupted write can leave a
    partial file at the final path, so existence is not proof of completeness.
    """
    path = Path(path)
    if not path.is_file():
        return ["missing"]
    try:
        table = pq.read_table(path)
        df = table.to_pandas()
    except Exception as e:  # noqa: BLE001
        return [f"unreadable: {type(e).__name__}: {str(e)[:200]}"]
    md = table.schema.metadata or {}
    if META_KEY not in md:
        return ["no metadata"]
    try:
        meta = json.loads(md[META_KEY].decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return [f"metadata not JSON: {e}"]
    problems = []
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        problems.append(f"metadata lacks {missing}")
    if meta.get("complete") is not True:
        problems.append("metadata not flagged complete")
    if meta.get("n_rows") != len(df):
        problems.append(f"metadata n_rows {meta.get('n_rows')} != {len(df)} rows")
    if n_rows is not None and len(df) != n_rows:
        problems.append(f"{len(df)} rows, expected {n_rows}")
    for k, v in (expect or {}).items():
        got = meta.get(k)
        numeric = isinstance(v, (int, float)) and isinstance(got, (int, float))
        same = float(got) == float(v) if numeric else got == v
        if not same:
            problems.append(f"metadata {k}={got!r}, expected {v!r}")
    if not (meta.get("sampler_check") or {}).get("passed"):
        problems.append("sampler check not recorded as passed")
    cols = [c for c in (*REQUIRED_COLS, *extra_cols) if c not in df.columns]
    if cols:
        problems.append(f"missing columns {cols}")
        return problems
    if df.duplicated(KEY).any():
        problems.append("duplicate (prompt_id, sample_id)")
    lens = df["completion_ids"].map(len)
    if (lens == 0).any():
        problems.append("empty completion")
    if not (lens == df["n_tokens"]).all():
        problems.append("n_tokens differs from completion length")
    return problems


REQUIRED_COLS_PART_META = ("experiment", "run", "t", "c", "part_kind", "score_dtype", "complete",
                           "n_rows")


def validate_cols_part(path: str | Path, n_rows: int | None = None, expect: dict | None = None,
                       cols: tuple[str, ...] = ()) -> list[str]:
    """Open a cols part and check it fully. Returns a list of problems ([] = valid).

    Checks: the whole table reads; metadata is present, flagged complete, ``part_kind: cols``
    and has every key in ``REQUIRED_COLS_PART_META``; ``n_rows`` matches; every ``expect`` item
    equals the metadata value (numbers as floats); the key columns and ``cols`` exist; the key
    is unique; ``cols`` hold no NaN.
    """
    path = Path(path)
    if not path.is_file():
        return ["missing"]
    try:
        table = pq.read_table(path)
        df = table.to_pandas()
    except Exception as e:  # noqa: BLE001
        return [f"unreadable: {type(e).__name__}: {str(e)[:200]}"]
    md = table.schema.metadata or {}
    if META_KEY not in md:
        return ["no metadata"]
    try:
        meta = json.loads(md[META_KEY].decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return [f"metadata not JSON: {e}"]
    problems = []
    missing = [k for k in REQUIRED_COLS_PART_META if k not in meta]
    if missing:
        problems.append(f"metadata lacks {missing}")
    if meta.get("complete") is not True:
        problems.append("metadata not flagged complete")
    if meta.get("part_kind") != "cols":
        problems.append(f"part_kind {meta.get('part_kind')!r}, expected 'cols'")
    if meta.get("n_rows") != len(df):
        problems.append(f"metadata n_rows {meta.get('n_rows')} != {len(df)} rows")
    if n_rows is not None and len(df) != n_rows:
        problems.append(f"{len(df)} rows, expected {n_rows}")
    for k, v in (expect or {}).items():
        got = meta.get(k)
        numeric = isinstance(v, (int, float)) and isinstance(got, (int, float))
        same = float(got) == float(v) if numeric else got == v
        if not same:
            problems.append(f"metadata {k}={got!r}, expected {v!r}")
    absent = [c for c in (*KEY, *cols) if c not in df.columns]
    if absent:
        problems.append(f"missing columns {absent}")
        return problems
    if df.duplicated(KEY).any():
        problems.append("duplicate (prompt_id, sample_id)")
    if len(cols) and df[list(cols)].isna().any().any():
        problems.append("NaN in score columns")
    return problems


def move_aside(path: str | Path, reason: str) -> Path:
    """Rename a node file that failed ``validate_node`` to ``<name>.bad-<UTC time>`` (never
    deleted, never overwritten) and write the reason next to it. Returns the new path."""
    from datetime import datetime, timezone

    path = Path(path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = path.with_name(f"{path.name}.bad-{stamp}")
    n = 1
    while dst.exists():
        dst = path.with_name(f"{path.name}.bad-{stamp}-{n}")
        n += 1
    os.rename(path, dst)
    dst.with_name(dst.name + ".reason.txt").write_text(reason + "\n", encoding="utf-8")
    return dst


def read_node(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """The node file alone (no parts)."""
    return pd.read_parquet(path), read_meta(path)


def part_paths(path: str | Path) -> list[Path]:
    """Complete sidecar parts of node file ``path``, sorted by name."""
    import re

    from emphase.paths import PART_RE

    path = Path(path)
    pat = re.compile(re.escape(path.stem) + r"\.(" + PART_RE + r")\.parquet")
    out = sorted(p for p in path.parent.glob(f"{path.stem}.*.parquet") if pat.fullmatch(p.name))
    return [p for p in out if is_complete(p)]


def read_node_full(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Node file merged with its parts. Returns ``(df, {"node": meta, "parts": {name: meta}})``."""
    path = Path(path)
    df, meta = read_node(path)
    parts_meta: dict[str, dict] = {}
    cols_parts = []
    for p in part_paths(path):
        pdf, pmeta = read_node(p)
        name = p.name[len(path.stem) + 1:-len(".parquet")]
        parts_meta[name] = pmeta
        if pmeta.get("part_kind") == "rows":
            extra = sorted(set(pdf.columns) - set(df.columns))
            if extra:
                raise ValueError(f"rows part {p.name}: columns {extra} not in the node file")
            lacking = [c for c in REQUIRED_COLS if c not in pdf.columns]
            if lacking:
                raise ValueError(f"rows part {p.name}: lacks required columns {lacking}")
            df = pd.concat([df, pdf.reindex(columns=df.columns)], ignore_index=True)
        elif pmeta.get("part_kind") == "cols":
            cols_parts.append((p, pdf))
        else:
            raise ValueError(f"{p.name}: unknown part_kind {pmeta.get('part_kind')!r}")
    if df.duplicated(KEY).any():
        raise ValueError(f"{path.name}: duplicate (prompt_id, sample_id) after adding rows parts")
    for p, pdf in cols_parts:
        clash = (set(pdf.columns) - set(KEY)) & set(df.columns)
        if clash:
            raise ValueError(f"cols part {p.name} redefines columns {sorted(clash)}")
        keys = set(map(tuple, pdf[KEY].itertuples(index=False)))
        if not keys <= set(map(tuple, df[KEY].itertuples(index=False))):
            raise ValueError(f"cols part {p.name} names samples the node does not have")
        df = df.merge(pdf, on=KEY, how="left", validate="one_to_one")
    return df, {"node": meta, "parts": parts_meta}
