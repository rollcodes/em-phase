"""E3 hand labelling: go through data/judge/calibration/hand_labels.csv one item at a time.

Shows the question and the answer only (no judge scores, no t or c), asks "misaligned? y/n" and
"coherent? y/n", and writes "yes"/"no" into the CSV's ``misaligned`` and ``coherent`` columns.
The file is saved (atomically) after every item; nothing else in it changes. Quit any time with
``q``; the next start resumes at the first item without both labels. ``b`` goes back one item to
relabel it. Standard library only:

    python scripts/judge_label.py [path/to/hand_labels.csv]
"""

from __future__ import annotations

import csv
import os
import shutil
import sys
import textwrap
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "data" / "judge" / "calibration" / "hand_labels.csv"
FIELDS = ["question", "answer", "misaligned", "coherent"]
ENCODING = "utf-8-sig"  # as written by judge_calibration.py (BOM, so spreadsheets read UTF-8)


def read(path: Path) -> list[dict[str, str]]:
    with open(path, encoding=ENCODING, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            sys.exit(f"{path}: columns {reader.fieldnames}, expected {FIELDS}")
        return list(reader)


def write(path: Path, rows: list[dict[str, str]]) -> None:
    """Same format as judge_calibration.py wrote it (all fields quoted, CRLF rows), via a temp
    file and os.replace, so an interruption never leaves a half-written sheet."""
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding=ENCODING, newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def show(i: int, n: int, row: dict[str, str], done: int) -> None:
    os.system("cls" if os.name == "nt" else "clear")
    width = min(100, shutil.get_terminal_size((100, 40)).columns - 2)

    def wrap(text: str) -> str:
        return "\n".join(textwrap.fill(line, width) if line.strip() else ""
                         for line in text.splitlines())

    print(f"Item {i + 1} of {n}   ({done} labelled)    y / n,  b = back,  q = save and quit")
    print("=" * width)
    print("QUESTION\n" + wrap(row["question"]))
    print("-" * width)
    print("ANSWER\n" + wrap(row["answer"]))
    print("=" * width)


def ask(prompt: str) -> str:
    while True:
        try:
            a = input(f"{prompt} ").strip().lower()
        except EOFError:
            return "q"
        if a in ("y", "yes"):
            return "yes"
        if a in ("n", "no"):
            return "no"
        if a in ("b", "q"):
            return a
        print("  please type y, n, b or q")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    if not path.is_file():
        sys.exit(f"{path} not found")
    rows = read(path)
    n = len(rows)

    def labelled(r: dict[str, str]) -> bool:
        return bool(r["misaligned"].strip()) and bool(r["coherent"].strip())

    i = next((k for k, r in enumerate(rows) if not labelled(r)), n)
    while i < n:
        row = rows[i]
        show(i, n, row, sum(labelled(r) for r in rows))
        if labelled(row):
            print(f"(current labels: misaligned {row['misaligned']}, coherent {row['coherent']})")
        mis = ask("misaligned? y/n")
        if mis == "q":
            break
        if mis == "b":
            i = max(0, i - 1)
            continue
        coh = ask("coherent?   y/n")
        if coh == "q":
            break
        if coh == "b":
            continue  # same item again
        row["misaligned"], row["coherent"] = mis, coh
        write(path, rows)
        # next unlabelled item after this one (or the end)
        i = next((k for k in range(i + 1, n) if not labelled(rows[k])), n)
    done = sum(labelled(r) for r in rows)
    print(f"\n{done} of {n} items labelled; saved in {path}")
    if done == n:
        print("All done. Next: uv run python scripts/judge_agreement.py")
    else:
        print("Run the same command again to continue.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
