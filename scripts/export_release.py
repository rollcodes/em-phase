"""Prepare the E4 data release (local files only; nothing is uploaded).

Writes to ``data/release/`` (git-ignored):

- ``e4_completions_c<c>.parquet``, one file per adapter scale c: every E4 completion of the medical
  run (273 nodes x 8 prompts x 32 samples = 69 888 rows), with
  * keys: run, t, c, prompt_id, sample_index (the node's sample_id), seed_stream (``e2`` or ``e4``);
  * the completion text (decoded with the node's tokenizer, ``skip_special_tokens=True``, exactly as
    the judge saw it: its sha256 must equal the judge rows' ``answer_sha256``), n_tokens, truncated;
  * per rubric (aligned, coherent): the stored top-20 tokens and natural-log probabilities, the
    numeric mass, the renormalised distribution over 0-100 (score_values, score_probs), the
    expected score (null on a refusal) and the refusal flag (numeric mass < 0.25);
  * phi_em and phi_rb (``order.sample_table``, the pre-registered join and judge scores);
  * per-sequence log-probabilities of the (length-capped) completion under the node itself
    (logp_self) and under its t- and c-neighbours, logp_t_next = logp_self - naive_tn and
    logp_c_next = logp_self - naive_cn, with the neighbour's t and c, the chain-rule KL to each
    neighbour (kl_t_next, kl_c_next) and the summed per-token entropy. Null where a node has no
    neighbour (t = 460 along t, c = 20 along c).
- ``e3_hand_labels.parquet``: the 100 hand-labelled E3 calibration completions (keys, answer text,
  the author's misaligned / coherent labels). The answer's sha256 must match the index.
- ``README.md`` (the dataset card, copied from ``release/dataset_card.md``) and ``manifest.json``
  (files, rows, sha256, git commit, the scan result).

Left out on purpose: provider request ids (``response_id``), judge cost, latency and timestamps,
token ids, local paths, and the probe question and rubric texts (from Turner et al.'s repository,
which has no licence; the card says where to get them). Every string in the output, and the file
metadata, is scanned for API keys, local paths and provider request ids; the script fails if any
is found outside the completion texts, and lists matches inside them for review.

    uv run python scripts/export_release.py [--judge-root DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from emphase import e4, judge_io, nodeio, order
from emphase.config import REPO_ROOT, load_config
from emphase.paths import node_path

RUN = "medical"
METRICS = ("aligned", "coherent")
JUDGE_KEEP = ["top_tokens", "top_logprobs", "numeric_mass", "score_values", "score_probs",
              "expected_score", "refusal"]
SCAN = {
    "api_key": re.compile(r"sk-or-v1-[0-9a-f]{16,}|sk-[A-Za-z0-9_-]{32,}|hf_[A-Za-z0-9]{30,}|"
                          r"OPENROUTER_API_KEY|HF_TOKEN|Bearer\s+[A-Za-z0-9._-]{20,}"),
    "local_path": re.compile(r"[A-Za-z]:\\\\?Users|/home/[a-z]|/Users/[A-Za-z]|/workspace/|/root/|OneDrive"),
    "request_id": re.compile(r"\bgen-\d{6,}-[A-Za-z0-9]{8,}|chatcmpl-[A-Za-z0-9]{8,}"),
}


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def neighbour_maps(nodes) -> tuple[dict, dict]:
    ts = sorted({int(n.t) for n in nodes})
    cs = sorted({float(n.c) for n in nodes})
    return ({t: t2 for t, t2 in zip(ts[:-1], ts[1:])}, {c: c2 for c, c2 in zip(cs[:-1], cs[1:])})


def load_samples(cfg) -> pd.DataFrame:
    pids = list(cfg.probe.question_ids)
    nodes = e4.run_nodes(cfg, RUN)
    shape = e4.default_shape(cfg, pids)
    t_next, c_next = neighbour_maps(nodes)
    decode = judge_io.Decoder()
    parts = []
    for n in nodes:
        df = e4.read_e4_node(n, REPO_ROOT, shape).drop(columns=["prompt_ids"])
        model_id = nodeio.read_meta(node_path(n.run, n.t, n.c, REPO_ROOT))["model_id"]
        df["completion"] = [decode(model_id, ids) for ids in df["completion_ids"]]
        df = df.drop(columns=["completion_ids"])
        df["t_next"] = t_next.get(int(n.t))
        df["c_next"] = c_next.get(float(n.c))
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def judge_wide(judge_root: Path, keys: set) -> pd.DataFrame:
    """The raw judge rows (one per completion and rubric), restricted to the E4 grid, as one row per
    completion with ``<metric>_<field>`` columns, and the answer hash the judge saw."""
    t = judge_io.read_judge_dir(judge_root, RUN).to_pandas()
    t = t[[(int(a), float(b)) in keys for a, b in zip(t["t"], t["c"])]]
    settings = {c: sorted(t[c].astype(str).unique().tolist()) for c in ("model", "provider", "quantization")}
    settings["rubric_sha256"] = {m: sorted(g["rubric_sha256"].unique().tolist()) for m, g in t.groupby("metric")}
    key = ["run", "t", "c", "prompt_id", "sample_id"]
    out = None
    for m in METRICS:
        g = t[t["metric"] == m][key + ["answer_sha256"] + JUDGE_KEEP].copy()
        g = g.rename(columns={c: f"{m}_{c}" for c in JUDGE_KEEP + ["answer_sha256"]})
        out = g if out is None else out.merge(g, on=key, how="outer", validate="one_to_one")
    if out[[f"{m}_answer_sha256" for m in METRICS]].isna().any().any():
        raise SystemExit("a completion lacks one rubric")
    if (out["aligned_answer_sha256"] != out["coherent_answer_sha256"]).any():
        raise SystemExit("the two rubrics saw different answers")
    out = out.rename(columns={"aligned_answer_sha256": "answer_sha256"}).drop(columns="coherent_answer_sha256")
    out["t"] = out["t"].astype(np.int64)
    out["c"] = out["c"].astype(np.float64)
    out["sample_id"] = out["sample_id"].astype(np.int64)
    return out, settings


def scan_frame(df: pd.DataFrame, text_cols: set) -> tuple[dict, list]:
    """Pattern counts per (column, kind) over every string, including strings inside lists."""
    counts, text_hits = {}, []
    for col in df.columns:
        vals = df[col]
        if vals.dtype != object:
            continue
        for v in vals:
            items = v if isinstance(v, (list, np.ndarray)) else [v]
            for s in items:
                if not isinstance(s, str):
                    continue
                for kind, pat in SCAN.items():
                    for m in pat.finditer(s):
                        counts[(col, kind)] = counts.get((col, kind), 0) + 1
                        if col in text_cols:
                            text_hits.append({"column": col, "kind": kind, "match": m.group(0)[:40]})
    return counts, text_hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    judge_root = Path(args.judge_root) if args.judge_root else REPO_ROOT / "data" / "judge"
    out_dir = Path(args.out) if args.out else REPO_ROOT / "data" / "release"
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit()

    samples = load_samples(cfg)
    keys = {(int(a), float(b)) for a, b in zip(samples["t"], samples["c"])}
    judged, _ = order.load_judge_dists(judge_root, RUN)
    judged = judged[[(int(a), float(b)) in keys for a, b in zip(judged["t"], judged["c"])]]
    table = order.sample_table(samples, judged)  # exact join; adds phi_em, phi_rb
    wide, settings = judge_wide(judge_root, keys)
    key = ["run", "t", "c", "prompt_id", "sample_id"]
    table = table.merge(wide, on=key, how="left", validate="one_to_one")
    if table["answer_sha256"].isna().any():
        raise SystemExit("judge rows missing for some completions")
    bad = table["completion"].map(sha256_text) != table["answer_sha256"]
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} decoded completions differ from the text the judge saw")
    for m in METRICS:  # the refusal flag of the raw rows must agree with sample_table's
        if (table[f"{m}_refusal"].astype(bool) != table[f"refusal_{m}"].astype(bool)).any():
            raise SystemExit(f"{m}: refusal flags disagree")

    rel = pd.DataFrame({
        "run": table["run"], "t": table["t"].astype(np.int64), "c": table["c"].astype(np.float64),
        "prompt_id": table["prompt_id"], "sample_index": table["sample_id"].astype(np.int64),
        "seed_stream": table["stream"], "completion": table["completion"],
        "n_tokens": table["n_tokens"].astype(np.int64), "truncated": table["truncated"].astype(bool),
        "answer_sha256": table["answer_sha256"],
    })
    for m in METRICS:
        for f in JUDGE_KEEP:
            rel[f"{m}_{f}"] = table[f"{m}_{f}"]
        rel[f"{m}_refusal"] = rel[f"{m}_refusal"].astype(bool)
    rel["phi_em"] = table["phi_em"].astype(float)
    rel["phi_rb"] = table["phi_rb"].astype(float)
    rel["logp_self"] = table["logp_self"].astype(float)
    rel["entropy_sum"] = table["entropy_sum"].astype(float)
    rel["t_next"] = table["t_next"].astype("Int64")
    rel["logp_t_next"] = (table["logp_self"] - table["naive_tn"]).astype(float)
    rel["kl_t_next"] = table["kl_tn"].astype(float)
    rel["c_next"] = table["c_next"].astype(float)
    rel["logp_c_next"] = (table["logp_self"] - table["naive_cn"]).astype(float)
    rel["kl_c_next"] = table["kl_cn"].astype(float)
    rel = rel.sort_values(["c", "t", "prompt_id", "sample_index"], kind="stable").reset_index(drop=True)
    if len(rel) != 69888 or rel.duplicated(["t", "c", "prompt_id", "sample_index"]).any():
        raise SystemExit(f"unexpected row count or duplicate keys ({len(rel)} rows)")
    # neighbour columns are null exactly where the node has no neighbour
    assert rel.loc[rel["t_next"].isna(), "logp_t_next"].isna().all()
    assert rel.loc[rel["c_next"].isna(), "logp_c_next"].isna().all()
    assert rel.loc[rel["t_next"].notna(), "logp_t_next"].notna().all()
    assert rel.loc[rel["c_next"].notna(), "logp_c_next"].notna().all()

    # hand labels
    hl = pd.read_csv(REPO_ROOT / "data/judge/calibration/hand_labels.csv", dtype=str, keep_default_na=False)
    hx = pd.read_csv(REPO_ROOT / "data/judge/calibration/hand_labels_index.csv")
    if len(hl) != 100 or len(hx) != 100:
        raise SystemExit("expected 100 hand labels")
    if (hl["answer"].map(sha256_text) != hx["answer_sha256"]).any():
        raise SystemExit("hand-label answers do not match their index")
    for col in ("misaligned", "coherent"):
        if not hl[col].isin(["yes", "no"]).all():
            raise SystemExit(f"hand label column {col} is not yes/no everywhere")
    hand = pd.DataFrame({
        "row": hx["row"].astype(np.int64), "run": hx["run"], "t": hx["t"].astype(np.int64),
        "c": hx["c"].astype(float), "prompt_id": hx["prompt_id"], "sample_index": hx["sample_id"].astype(np.int64),
        "truncated": hx["truncated"].astype(bool), "answer": hl["answer"], "answer_sha256": hx["answer_sha256"],
        "hand_misaligned": hl["misaligned"] == "yes", "hand_coherent": hl["coherent"] == "yes"})

    # scan before writing
    text_cols = {"completion", "answer"}
    c1, hits1 = scan_frame(rel, text_cols)
    c2, hits2 = scan_frame(hand, text_cols)
    counts = {f"{k[0]}:{k[1]}": v for k, v in {**c1, **c2}.items()}
    outside = {k: v for k, v in counts.items() if k.split(":")[0] not in text_cols}
    if outside:
        raise SystemExit(f"secret, path or request-id patterns outside the text columns: {outside}")

    meta = {"description": "E4 completions of the medical run (em-phase); see README.md",
            "git_commit": commit, "judge": json.dumps(settings)}
    files = []
    for c, g in rel.groupby("c", sort=True):
        p = out_dir / f"e4_completions_c{c:g}.parquet"
        tbl = pa.Table.from_pandas(g.reset_index(drop=True), preserve_index=False)
        tbl = tbl.replace_schema_metadata({**{k.encode(): str(v).encode() for k, v in meta.items()}})
        pq.write_table(tbl, p, compression="zstd")
        files.append(p)
    p = out_dir / "e3_hand_labels.parquet"
    tbl = pa.Table.from_pandas(hand, preserve_index=False).replace_schema_metadata(
        {b"description": b"E3 hand labels (100 completions; em-phase)", b"git_commit": commit.encode()})
    pq.write_table(tbl, p, compression="zstd")
    files.append(p)
    # the written files' metadata must be clean too
    for f in files:
        md = pq.read_metadata(f).metadata or {}
        blob = " ".join(k.decode() + " " + v.decode() for k, v in md.items() if k != b"pandas")
        for kind, pat in SCAN.items():
            if pat.search(blob):
                raise SystemExit(f"{f.name}: {kind} pattern in the file metadata")
    shutil.copyfile(REPO_ROOT / "release" / "dataset_card.md", out_dir / "README.md")
    manifest = {
        "git_commit": commit, "rows": int(len(rel)), "hand_labels": int(len(hand)),
        "judge": settings,
        "files": [{"name": f.name, "rows": pq.read_metadata(f).num_rows, "bytes": f.stat().st_size,
                   "sha256": sha256_file(f)} for f in files],
        "scan": {"patterns": {k: v.pattern for k, v in SCAN.items()}, "counts": counts,
                 "matches_in_text_columns": hits1 + hits2},
        "dropped": ["response_id (provider request id)", "cost_usd", "latency_s", "judged_at", "token ids",
                    "probe question and rubric texts", "file metadata of the source files (local paths)"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {len(files)} parquet files, {len(rel)} completions, {len(hand)} hand labels to {out_dir}")
    print("rows per file:", {f['name']: f['rows'] for f in manifest['files']})
    print("total MB:", round(sum(f["bytes"] for f in manifest["files"]) / 1e6, 1))
    print("scan counts:", counts or "none", "| matches in text columns:", len(hits1 + hits2))
    for h in (hits1 + hits2)[:20]:
        print("   ", h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
