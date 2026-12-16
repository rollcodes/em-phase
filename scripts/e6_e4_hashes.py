"""sha256 manifest of E4's node and judge files, so E6 can show that it never touched them
(README §5, "E6", item 11).

    uv run python scripts/e6_e4_hashes.py --write     # once, before any E6 data: data/e6/e4_hashes.json
    uv run python scripts/e6_e4_hashes.py             # check (exit 1 if a listed file changed)
    uv run python scripts/e6_e4_hashes.py --l-sources       # only the E4 files the L arm reads
    uv run python scripts/e6_e4_hashes.py --list-l-sources  # their paths, one per line (for tar)

Covers every ``*.parquet`` in ``data/nodes/<run>/`` (E2's node files and E4's nodes and parts)
and ``data/judge/<run>/`` (E3/E4 judge files). The check compares every listed file that is
present; a directory that is absent altogether (e.g. the judge files on a pod) is reported and
skipped; a listed file missing from a present directory, a changed file, or a new file in a
listed directory is a failure. ``--write`` refuses to overwrite an existing manifest.

``--l-sources`` checks only the 84 E4 files the 48 L files are scored from
(``e6.l_source_rels``: the E4 nodes at E6's (t, c), with E2's file and the three E4 parts of each
reused node at c = 5): each must be present and equal to the manifest, other files are not
looked at. This is the check for a pod volume that holds only these files
(``cloud/send_e6_sources.sh`` copies them).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from emphase.config import REPO_ROOT, load_config
from emphase.e6 import E4_HASHES, check_e4_hashes, l_source_rels, sha256_file

GROUPS = ("data/nodes/{run}", "data/judge/{run}")


def listing(root: Path, run: str) -> dict[str, list[str]]:
    out = {}
    for g in GROUPS:
        d = root / g.format(run=run)
        out[g.format(run=run)] = (sorted(f"{g.format(run=run)}/{p.name}" for p in d.glob("*.parquet"))
                                  if d.is_dir() else None)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--root", default=None)
    ap.add_argument("--manifest", default=None, help="default: data/e6/e4_hashes.json")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--l-sources", action="store_true",
                    help="check only the E4 files the L arm reads (all must be present)")
    ap.add_argument("--list-l-sources", action="store_true",
                    help="print the repo-relative paths of those files, one per line, and exit")
    args = ap.parse_args()
    root = Path(args.root) if args.root else REPO_ROOT
    man = Path(args.manifest) if args.manifest else root / "data" / "e6" / E4_HASHES

    if args.l_sources or args.list_l_sources:
        rels = l_source_rels(load_config(), args.run)
        if args.list_l_sources:
            print("\n".join(rels))
            return 0
        res = check_e4_hashes(man, root, rels)
        bad = res["changed"] + res["missing"] + res["not_in_manifest"]
        size = sum((root / r).stat().st_size for r in res["checked"]) / 1e6
        print(f"L-arm sources: {len(res['checked'])} of {len(rels)} E4 files present and equal to "
              f"{man.name} ({size:.1f} MB); {len(res['changed'])} changed, {len(res['missing'])} "
              f"missing, {len(res['not_in_manifest'])} not in the manifest")
        for k in ("changed", "missing", "not_in_manifest"):
            for r in res[k][:10]:
                print(f"  {k.upper()}: {r}")
        print(f"L sources: {'OK' if not bad else 'NOT OK'}")
        return 0 if not bad else 1

    groups = listing(root, args.run)

    if args.write:
        if man.exists():
            print(f"{man} exists; not overwriting")
            return 1
        if any(v is None for v in groups.values()):
            print(f"a directory is missing: {[k for k, v in groups.items() if v is None]}")
            return 1
        files = {rel: sha256_file(root / rel) for v in groups.values() for rel in v}
        man.parent.mkdir(parents=True, exist_ok=True)
        man.write_text(json.dumps({
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run": args.run, "purpose": "E4 node and judge files before E6 (README §5, E6 item 11)",
            "counts": {k: len(v) for k, v in groups.items()}, "files": files}, indent=0),
            encoding="utf-8")
        print(f"wrote {man}: {', '.join(f'{len(v)} in {k}' for k, v in groups.items())}")
        return 0

    listed = json.loads(man.read_text(encoding="utf-8"))["files"]
    ok = True
    for g, present in groups.items():
        rels = [r for r in listed if r.startswith(g + "/")]
        if present is None:
            print(f"{g}: directory absent here; {len(rels)} listed files not checked")
            continue
        res = check_e4_hashes(man, root, rels)
        extra = sorted(set(present) - set(rels))
        print(f"{g}: {len(res['checked'])} of {len(rels)} listed files unchanged; "
              f"{len(res['changed'])} changed, {len(res['missing'])} missing, {len(extra)} not listed")
        for k in ("changed", "missing"):
            for r in res[k][:10]:
                print(f"  {k.upper()}: {r}")
        for r in extra[:10]:
            print(f"  NOT LISTED: {r}")
        ok &= not (res["changed"] or res["missing"] or extra)
    print(f"E4 hashes: {'OK' if ok else 'NOT OK'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
