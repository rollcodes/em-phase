"""E3 check: every score "0".."100" is a single token of the Llama 3 tokenizer.

Downloads tokenizer files only (``tokenizer.json``, ``tokenizer_config.json``) from
``judge.tokenizer_repo`` (meta-llama, gated); if that is refused, from ``judge.tokenizer_mirror``
(ungated) and says so. Encodes each string without special tokens, checks it is one token that
decodes back to itself, and also reports the " k" (leading space) spellings. Writes
``data/judge/checks/tokenizer_check.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from emphase.config import REPO_ROOT, load_config


def fetch(repo: str) -> tuple[Path, str]:
    from huggingface_hub import HfApi, hf_hub_download

    path = Path(hf_hub_download(repo, "tokenizer.json"))
    hf_hub_download(repo, "tokenizer_config.json")
    sha = HfApi().model_info(repo).sha
    return path, sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "judge" / "checks" /
                                         "tokenizer_check.json"))
    args = ap.parse_args()
    jc = load_config().judge
    source, note = jc.tokenizer_repo, None
    try:
        path, sha = fetch(jc.tokenizer_repo)
    except Exception as e:  # noqa: BLE001 - gated repo: 401/403 (GatedRepoError)
        note = (f"{jc.tokenizer_repo} refused ({type(e).__name__}); used the ungated mirror "
                f"{jc.tokenizer_mirror}")
        print(note)
        source = jc.tokenizer_mirror
        path, sha = fetch(jc.tokenizer_mirror)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    rows, bad, space_single = [], [], 0
    for k in range(101):
        s = str(k)
        ids = tok.encode(s, add_special_tokens=False).ids
        ok = len(ids) == 1 and tok.decode(ids) == s
        sp = tok.encode(" " + s, add_special_tokens=False).ids
        space_single += len(sp) == 1
        rows.append({"s": s, "ids": ids, "single": ok, "space_ids": sp})
        if not ok:
            bad.append(s)
    out = {
        "source_repo": source, "revision": sha, "note": note,
        "tokenizer_json_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "vocab_size": tok.get_vocab_size(),
        "all_single_tokens": not bad, "not_single": bad,
        "space_prefixed_single": space_single,
        "tokens": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"tokenizer: {source} @ {sha} (vocab {out['vocab_size']}, tokenizer.json sha256 "
          f"{out['tokenizer_json_sha256'][:16]}...)")
    print(f"'0'..'100' single tokens: {101 - len(bad)}/101" + (f"; not single: {bad}" if bad
                                                               else ""))
    print(f"' 0'..' 100' (leading space) single tokens: {space_single}/101")
    print(f"ids: 0 -> {rows[0]['ids']}, 7 -> {rows[7]['ids']}, 42 -> {rows[42]['ids']}, "
          f"100 -> {rows[100]['ids']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
