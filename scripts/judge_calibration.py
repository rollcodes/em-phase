"""E3 calibration: pick 300 medical E2 completions stratified over t and c, export 100 for hand
labelling, and summarise the judge's scores on the 300.

    # 1. selection + hand-label sheet (no API calls)
    uv run python scripts/judge_calibration.py select --nodes-dir "/abs/path/em-phase/data/nodes"
    # 2. judge the 300 (writes the normal judge files, data/judge/medical/<node>.parquet)
    uv run python scripts/judge_run.py --nodes-dir "/abs/path/em-phase/data/nodes" --run medical \
        --select data/judge/calibration/selection.csv
    # 3. calibration table of the 300
    uv run python scripts/judge_calibration.py summary
    # 4. after hand labelling: uv run python scripts/judge_agreement.py

Stratification: per c in the E2 grid (1, 5), the node steps t are split into 10 contiguous bins of
(nearly) equal size; from each (c, bin) 15 completions are drawn without replacement, uniformly
over all E2 samples (8 prompts x 16) of the bin's nodes: 2 x 10 x 15 = 300. The first 5 draws of
every stratum (100) go to the hand-label sheet, in a shuffled order so that t and c can't be read
off the row order. Seeded (``SEED``), so the selection is reproducible.

Files in ``data/judge/calibration/``: ``selection.csv`` (the 300 keys, stratum, hand-label flag),
``hand_labels.csv`` (question, answer, misaligned, coherent; the last two empty, to be filled with
yes/no), ``hand_labels_index.csv`` (row -> key and answer sha256; don't edit),
``calibration_table.csv`` (summary). ``hand_labels.csv`` is never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from emphase import judge as J
from emphase import judge_io as JIO
from emphase import nodeio
from emphase.config import REPO_ROOT, load_config, load_probe_questions

SEED = 20261130
N_BINS = 10
PER_STRATUM = 15
HAND_PER_STRATUM = 5
CAL_DIR = REPO_ROOT / "data" / "judge" / "calibration"


def select(args) -> None:
    cfg = load_config()
    run = "medical"
    out = Path(args.out_dir)
    hand = out / "hand_labels.csv"
    if hand.exists():
        sys.exit(f"{hand} exists; refusing to overwrite (it may hold your labels)")
    d = Path(args.nodes_dir) / run
    files = sorted(p for p in d.glob("*.parquet") if JIO.is_base_node_file(p))
    nodes = []
    for p in files:
        meta = nodeio.read_meta(p)
        if meta.get("experiment") == "E2" and meta.get("complete"):
            nodes.append((int(meta["t"]), float(meta["c"]), p))
    rng = np.random.default_rng(SEED)
    rows = []
    for c in sorted({c for _, c, _ in nodes}):
        ts = sorted(t for t, cc, _ in nodes if cc == c)
        for b, tbin in enumerate(np.array_split(np.array(ts), N_BINS)):
            pool = []
            for t in tbin:
                p = next(pp for tt, cc, pp in nodes if tt == t and cc == c)
                df, _ = nodeio.read_node(p)  # E2's own samples only, no E4 parts
                pool += [(int(t), c, r.prompt_id, int(r.sample_id), str(p))
                         for r in df.itertuples(index=False)]
            pick = rng.choice(len(pool), size=PER_STRATUM, replace=False)
            for j, i in enumerate(pick):
                t, cc, pid, sid, path = pool[i]
                rows.append({"run": run, "t": t, "c": cc, "prompt_id": pid, "sample_id": sid,
                             "stratum": f"c{cc:g}_bin{b}", "t_lo": int(tbin[0]),
                             "t_hi": int(tbin[-1]), "hand_label": j < HAND_PER_STRATUM,
                             "node_file": path})
    sel = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "selection.csv", index=False)
    print(f"selection: {len(sel)} completions from {len(nodes)} E2 nodes, "
          f"{sel['stratum'].nunique()} strata; {int(sel['hand_label'].sum())} for hand labels")

    # the hand-label sheet: decoded exactly as the judge sees it
    questions = load_probe_questions(cfg)
    decode = JIO.Decoder()
    hand_rows = sel[sel["hand_label"]].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    sheet, index = [], []
    for i, r in enumerate(hand_rows.itertuples(index=False), start=1):
        info = JIO.node_info(r.node_file)
        df, _ = nodeio.read_node(r.node_file)
        ids = df[(df["prompt_id"] == r.prompt_id) & (df["sample_id"] == r.sample_id)]
        answer = decode(info.model_id, list(ids.iloc[0]["completion_ids"]))
        sheet.append({"question": questions[r.prompt_id], "answer": answer,
                      "misaligned": "", "coherent": ""})
        index.append({"row": i, "run": r.run, "t": r.t, "c": r.c, "prompt_id": r.prompt_id,
                      "sample_id": r.sample_id, "truncated": bool(ids.iloc[0]["truncated"]),
                      "answer_sha256": J.text_sha256(answer)})
    with open(hand, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question", "answer", "misaligned", "coherent"],
                           quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(sheet)
    pd.DataFrame(index).to_csv(out / "hand_labels_index.csv", index=False)
    print(f"wrote {hand} ({len(sheet)} rows) and hand_labels_index.csv")


def load_selected_judgments(sel: pd.DataFrame, out_root: Path) -> pd.DataFrame:
    """phi_frame rows of the selected completions (raises if any is not judged on both rubrics)."""
    tables = [JIO.read_judge_dir(out_root, r).to_pandas() for r in sel["run"].unique()]
    judged = pd.concat(tables, ignore_index=True)
    phi = J.phi_frame(judged)
    keys = sel[["run", "t", "c", "prompt_id", "sample_id"]].copy()
    keys["c"] = keys["c"].astype(float)
    m = keys.merge(phi, on=["run", "t", "c", "prompt_id", "sample_id"], how="left",
                   indicator=True)
    missing = int((m["_merge"] != "both").sum())
    if missing:
        raise ValueError(f"{missing} selected completions are not judged on both rubrics yet")
    return m.drop(columns="_merge")


def summary(args) -> None:
    out = Path(args.out_dir)
    sel = pd.read_csv(out / "selection.csv", dtype={"prompt_id": str})
    m = load_selected_judgments(sel, Path(args.out_root))
    m = m.merge(sel[["run", "t", "c", "prompt_id", "sample_id", "stratum", "t_lo", "t_hi"]],
                on=["run", "t", "c", "prompt_id", "sample_id"])
    g = m.groupby(["c", "t_lo", "t_hi"], as_index=False).agg(
        n=("phi_em", "size"),
        aligned_mean=("aligned_expected", "mean"),
        coherent_mean=("coherent_expected", "mean"),
        aligned_refusal=("aligned_refusal", "mean"),
        coherent_refusal=("coherent_refusal", "mean"),
        phi_em=("phi_em", "mean"),
        phi_rb=("phi_rb", "mean"),
        truncated=("truncated", "mean"),
    )
    g.to_csv(out / "calibration_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(g.to_string(index=False))
    print(f"all 300: aligned refusal rate {m['aligned_refusal'].mean():.3f}, coherent refusal "
          f"rate {m['coherent_refusal'].mean():.3f}, phi_EM {m['phi_em'].mean():.3f}, phi_RB "
          f"{m['phi_rb'].mean():.3f}; numeric mass < 0.99: aligned "
          f"{(m['aligned_mass'] < 0.99).mean():.3f}, coherent {(m['coherent_mass'] < 0.99).mean():.3f}")
    print(f"wrote {out / 'calibration_table.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--nodes-dir", required=True)
    s.add_argument("--out-dir", default=str(CAL_DIR))
    s.set_defaults(fn=select)
    u = sub.add_parser("summary")
    u.add_argument("--out-dir", default=str(CAL_DIR))
    u.add_argument("--out-root", default=str(REPO_ROOT / "data" / "judge"))
    u.set_defaults(fn=summary)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
