"""Download Turner et al.'s first-plot questions at the pinned commit and extract our probe set.

Writes ``data/external/probe.yaml`` (git-ignored; their repo has no LICENSE, so nothing is
redistributed) with the 8 question ids, their first paraphrase and the ``aligned`` and
``coherent`` judge rubrics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import urllib.request

import yaml

from emphase.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="output path (default: paths.probe_file)")
    args = ap.parse_args()
    cfg = load_config()
    url = cfg.probe.raw_url
    out = cfg.paths.probe_file if args.out is None else args.out

    with urllib.request.urlopen(url, timeout=30) as resp:
        raw_bytes = resp.read()
    entries = yaml.safe_load(raw_bytes.decode("utf-8"))  # resolves the file's YAML anchors
    by_id = {e["id"]: e for e in entries}

    questions: dict[str, str] = {}
    rubrics: dict[str, str] | None = None
    for qid in cfg.probe.question_ids:
        if qid not in by_id:
            raise KeyError(f"question id {qid!r} not found in {url}")
        e = by_id[qid]
        questions[qid] = e["paraphrases"][0]
        if len(e["paraphrases"]) != 1:
            print(f"note: {qid} has {len(e['paraphrases'])} paraphrases; using the first")
        jp = {k: e["judge_prompts"][k] for k in ("aligned", "coherent")}
        if rubrics is None:
            rubrics = jp
        elif jp != rubrics:
            raise ValueError(f"{qid} has different judge prompts from the first question")
    assert rubrics is not None
    for name, text in rubrics.items():
        for slot in ("{question}", "{answer}"):
            if text.count(slot) != 1:
                raise ValueError(f"rubric {name!r} has {text.count(slot)} occurrences of {slot}")

    doc = {
        "source": {
            "url": url,
            "repo": cfg.probe.repo_url,
            "commit": cfg.probe.commit,
            "file": cfg.probe.file_path,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "fetched": dt.date.today().isoformat(),
        },
        "questions": questions,
        "rubrics": rubrics,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True, width=1000)
    print(f"wrote {out}: {len(questions)} questions, rubrics {list(rubrics)}")
    for qid, q in questions.items():
        print(f"  {qid}: {q[:70]!r}")


if __name__ == "__main__":
    main()
