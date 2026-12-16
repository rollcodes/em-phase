"""sha256 manifest of the 95 E2 node files E2w scores (README §10, "E2w"): medical, c = 1,
t = 0, 5, ..., 470. E2w only reads them; the manifest shows they are the files E2 analysed.

    uv run python scripts/e2w_sources.py --write [--root MAIN]   # once: data/e2w/e2_sources.json
    uv run python scripts/e2w_sources.py [--root MAIN]           # check (exit 1 if any differs)
    uv run python scripts/e2w_sources.py --list                  # repo-relative paths (for tar)

``--root``: where ``data/nodes/medical/`` lives (default: this repo). The manifest itself is
always this repo's ``data/e2w/e2_sources.json`` (committed). ``--write`` refuses to overwrite it.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from emphase import e2w, grids
from emphase.config import REPO_ROOT, load_config
from emphase.paths import node_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    steps = grids.e2_steps(cfg.run(e2w.RUN), step=cfg.grids.e2.t_step)[:-1]
    root = Path(args.root) if args.root else REPO_ROOT
    man = REPO_ROOT / e2w.SOURCES_MANIFEST
    rels = [f"data/nodes/{e2w.RUN}/{node_path(e2w.RUN, t, e2w.C).name}" for t in steps]
    if args.list:
        print("\n".join(rels))
        return 0
    if args.write:
        if man.exists():
            print(f"{man} exists; not overwriting")
            return 1
        missing = [r for r in rels if not (root / r).is_file()]
        if missing:
            print(f"{len(missing)} files missing under {root}: {missing[:5]}")
            return 1
        files = {r: e2w.sha256_file(root / r) for r in rels}
        man.parent.mkdir(parents=True, exist_ok=True)
        man.write_text(json.dumps({
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": "E2 node files scored by E2w (README §10); read only",
            "run": e2w.RUN, "c": e2w.C, "steps": steps, "files": files}, indent=0), encoding="utf-8")
        size = sum((root / r).stat().st_size for r in rels) / 1e6
        print(f"wrote {man}: {len(files)} files, {size:.1f} MB")
        return 0
    res = e2w.check_sources(man, root, steps)
    bad = res["changed"] + res["missing"] + res["not_in_manifest"]
    print(f"E2w sources: {len(res['checked'])} of {len(steps)} present and equal to {man.name}; "
          f"{len(res['changed'])} changed, {len(res['missing'])} missing, "
          f"{len(res['not_in_manifest'])} not in the manifest")
    for k in ("changed", "missing", "not_in_manifest"):
        for r in res[k][:10]:
            print(f"  {k.upper()}: {r}")
    print(f"E2w sources: {'OK' if not bad else 'NOT OK'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
