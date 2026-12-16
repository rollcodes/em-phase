"""Write ``data/external/rendered_prompt_example.txt``: the chat-template rendering of the
first probe question (README §7), the reference that ``scripts/smoke_14b.py`` compares the
14B tokenizers against.

The file is committed (force-added, since ``data/`` is git-ignored; the write-up cites it), so
on the pod this script normally only checks its sha256. If it is missing it is rendered with the
0.5B tokenizer, which is what the laptop file was made with, and must match the laptop file's
sha256 below. An existing file is checked, never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import sys

from emphase.config import load_config, load_probe_questions
from emphase.sample import render_prompt

REFERENCE_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"
# sha256 of the laptop's data/external/rendered_prompt_example.txt (UTF-8), 2026-11-25.
EXPECTED_SHA256 = "eeccee41a6528cb8c611ef6e930758c63eb23f5745cca666fcbdcf4ebc05557b"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", default=REFERENCE_TOKENIZER)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    cfg = load_config()
    out = cfg.paths.external_dir / "rendered_prompt_example.txt"
    if out.is_file():
        h = sha256_text(out.read_text(encoding="utf-8"))
        ok = h == EXPECTED_SHA256
        print(f"{out} exists; sha256 {'matches' if ok else 'DIFFERS FROM'} the laptop reference")
        return 0 if ok else 1
    q0 = next(iter(load_probe_questions(cfg).values()))
    text = render_prompt(AutoTokenizer.from_pretrained(args.tokenizer), q0)
    if sha256_text(text) != EXPECTED_SHA256:
        print(f"rendering with {args.tokenizer} does not match the laptop reference sha256; "
              f"not writing {out}")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    print(f"wrote {out} (sha256 matches the laptop reference)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
