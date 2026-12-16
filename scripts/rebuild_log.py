"""Rebuild a run's jsonl log from the shell log(s) of ``cloud/run_block.sh`` (bookkeeping only).

``e2_kl_speed.py`` prints every log record to stdout as the same JSON line it writes to
``logs/e2_<run>.jsonl``, so the shell log holds a full copy. In E2 block 1 the jsonl on the
global volume lost 50 of 190 node records (appends); this script restores it exactly from the
shell log: every JSON line with "time" and "event" is taken in order, nothing is computed or
invented. It checks that every record of the current (lossy) jsonl is among them, keeps the old
file as ``<name>.lossy`` and writes the rebuilt file in one write.

    uv run python scripts/rebuild_log.py --run medical --shell-log /workspace/logs/e2_medical-5-medical-1_*.log
Refuses if ``<name>.lossy`` exists already or a lossy record is missing from the shell log.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from pathlib import Path

from emphase.config import REPO_ROOT


def records(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "time" in r and "event" in r:
            out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--shell-log", nargs="+", required=True, help="run_block.sh log(s), in order")
    ap.add_argument("--log", default=None, help="jsonl to rebuild (default logs/e2_<run>.jsonl)")
    args = ap.parse_args()
    target = Path(args.log) if args.log else REPO_ROOT / "logs" / f"e2_{args.run}.jsonl"
    lossy = target.with_name(target.name + ".lossy")
    if lossy.exists():
        print(f"{lossy} exists already; not rebuilding twice")
        return 1
    shells = [Path(p) for pat in args.shell_log for p in sorted(glob.glob(pat))]
    rebuilt = [r for p in shells for r in records(p)]
    rebuilt = [r for r in rebuilt if r.get("run", args.run) == args.run or r.get("event") == "node"]
    old = records(target) if target.is_file() else []
    key = lambda r: json.dumps(r, sort_keys=True)  # noqa: E731
    have = collections.Counter(key(r) for r in rebuilt)
    missing = [r for r in old if have[key(r)] == 0]
    cnt = lambda rs: dict(collections.Counter(r["event"] for r in rs))  # noqa: E731
    print(f"shell logs: {[p.name for p in shells]}")
    print(f"current {target.name}: {len(old)} records {cnt(old)}")
    print(f"rebuilt from shell logs: {len(rebuilt)} records {cnt(rebuilt)}")
    if missing:
        print(f"{len(missing)} records of the current log are not in the shell logs; not rebuilding")
        return 1
    if target.is_file():
        os.rename(target, lossy)
    target.write_text("".join(json.dumps(r) + "\n" for r in rebuilt), encoding="utf-8")
    print(f"kept the old log as {lossy.name}; wrote {target} ({len(rebuilt)} records); every old "
          f"record is in the rebuilt file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
