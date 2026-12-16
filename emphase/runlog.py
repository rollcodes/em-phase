"""The jsonl run log (``logs/e2_<run>.jsonl``), written so that the global volume keeps every
record.

On the global volume (object-backed, eventually consistent, last write wins) repeated
open-append-close calls lost 50 of 190 records in E2 block 1, while files written in one go
(node files, the shell log of a single writer) arrived intact. So the log is kept on the
container disk (``~/.emphase_logs/``) and, after every record, the whole file is copied to its
place on the volume in one write. At the start the local copy is seeded from the volume's file
if the volume has more. Off RunPod (laptop) the same code works with both paths local.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

LOCAL_DIR = Path.home() / ".emphase_logs"


class RunLog:
    def __init__(self, volume_path: str | Path, local_dir: str | Path | None = None,
                 echo: bool = True) -> None:
        self.volume_path = Path(volume_path)
        self.local_path = Path(local_dir or LOCAL_DIR) / self.volume_path.name
        self.echo = echo
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        self.volume_path.parent.mkdir(parents=True, exist_ok=True)
        vol = self.volume_path.read_bytes() if self.volume_path.is_file() else b""
        loc = self.local_path.read_bytes() if self.local_path.is_file() else b""
        if len(vol) > len(loc):  # e.g. a new pod: continue from the volume's copy
            self.local_path.write_bytes(vol)

    def write(self, rec: dict) -> dict:
        rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **rec}
        line = json.dumps(rec) + "\n"
        with open(self.local_path, "a", encoding="utf-8") as f:
            f.write(line)
        self.sync()
        if self.echo:
            print(line.rstrip("\n"), flush=True)
        return rec

    def sync(self) -> None:
        """Copy the whole local log to the volume in one write (no append, no rename)."""
        self.volume_path.write_bytes(self.local_path.read_bytes())
