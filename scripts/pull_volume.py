"""Download results from a *network* volume to the laptop through RunPod's S3-compatible API
(AWS CLI; no pod needs to run). Not applicable to this project's volume, which is a global
volume (configs/default.yaml, cloud.volume_type); kept for a future network volume.

    uv run python scripts/pull_volume.py --run medical            # nodes + logs
    uv run python scripts/pull_volume.py --find-datacenter        # which endpoint holds the volume
    uv run python scripts/pull_volume.py --run medical --dry-run  # print the aws commands only

What goes where (volume path -> laptop path, relative to em-phase/):
    em-phase-data/nodes/<run>/  -> data/nodes/<run>/
    em-phase-data/logs/         -> logs/pod/             (e2_<run>.jsonl, smoke report, ...)
    logs/                       -> logs/pod/workspace/   (shell logs, stop.log, setup, smoke.txt)

Credentials: the AWS CLI's own credentials file (`aws configure`: access key = your RunPod
user id `user_...`, secret = the S3 API key `rps_...`). This script never reads, prints or
stores them; it only calls `aws`. The volume id (the bucket name) and the data centre are in
configs/default.yaml (`cloud:`); `--find-datacenter` tries a read-only HeadBucket on every data
centre RunPod lists for the S3 API (docs.runpod.io/storage/s3-api, read 2026-11-27).

Node files are written once on the pod and never changed, so a file that is complete locally is
never downloaded again (`aws s3 sync --size-only` plus a completeness check afterwards).
Exit code 1 if a download fails or a downloaded node file is incomplete.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from emphase import nodeio
from emphase.config import DEFAULT_CONFIG, REPO_ROOT

# RunPod's S3 API data centres (docs.runpod.io/storage/s3-api, 2026-11-27).
S3_DATACENTERS = ["EU-CZ-1", "EU-RO-1", "EUR-IS-1", "EUR-NO-1", "US-CA-2", "US-GA-2", "US-IL-1",
                  "US-KS-2", "US-MD-1", "US-MO-1", "US-MO-2", "US-NC-1", "US-NC-2", "US-NE-1",
                  "US-WA-1"]


def endpoint(dc: str) -> str:
    return f"https://s3api-{dc.lower()}.runpod.io/"


def aws_env() -> dict:
    env = dict(os.environ)
    env.setdefault("AWS_RETRY_MODE", "standard")  # RunPod's advice for intermittent 502s
    env.setdefault("AWS_MAX_ATTEMPTS", "10")
    return env


def aws(args: list[str], dc: str, dry: bool, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = ["aws", *args, "--region", dc, "--endpoint-url", endpoint(dc)]
    print("$ " + " ".join(cmd), flush=True)
    if dry:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return subprocess.run(cmd, env=aws_env(), text=True,
                          capture_output=capture)


def cloud_cfg() -> dict:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    return raw.get("cloud") or {}


def find_datacenter(volume: str) -> str | None:
    for dc in S3_DATACENTERS:
        r = subprocess.run(["aws", "s3api", "head-bucket", "--bucket", volume, "--region", dc,
                            "--endpoint-url", endpoint(dc)], env=aws_env(), text=True,
                           capture_output=True)
        status = "found" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["no"])[-1][:90]
        print(f"  {dc:<9} {status}", flush=True)
        if r.returncode == 0:
            return dc
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], help="run to download (repeatable)")
    ap.add_argument("--volume-id", default=None, help="default: cloud.volume_id")
    ap.add_argument("--datacenter", default=None, help="default: cloud.datacenter")
    ap.add_argument("--find-datacenter", action="store_true")
    ap.add_argument("--no-logs", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cc = cloud_cfg()
    if cc.get("volume_type") == "global" and args.volume_id is None:
        print("cloud.volume_type is 'global': RunPod's S3-compatible API works with network "
              "volumes only (docs.runpod.io/storage/s3-api), so this script cannot reach it. Copy "
              "the files over SSH from a pod instead (README §7a, step 6).")
        return 1
    if shutil.which("aws") is None and not args.dry_run:
        print("aws CLI not found: install AWS CLI v2 and run `aws configure` (README §7a)")
        return 1
    volume = args.volume_id or cc.get("volume_id")
    if not volume:
        print("no volume id: set cloud.volume_id in configs/default.yaml or pass --volume-id")
        return 1
    dc = args.datacenter or cc.get("datacenter")
    if args.find_datacenter or dc is None:
        print(f"looking for volume {volume} (read-only HeadBucket per data centre):")
        if args.dry_run:
            print("  (dry run: not contacting any endpoint)")
            return 0
        dc = find_datacenter(volume)
        if dc is None:
            print("volume not found at any S3 API data centre: either its data centre has no S3 "
                  "API, or the credentials are wrong (`aws configure list`)")
            return 1
        print(f"volume is in {dc}; set `datacenter: {dc}` under cloud: in configs/default.yaml")
        if args.find_datacenter:
            return 0

    ok = True
    jobs = [(f"s3://{volume}/em-phase-data/nodes/{run}/", REPO_ROOT / "data" / "nodes" / run)
            for run in args.run]
    if not args.no_logs:
        jobs += [(f"s3://{volume}/em-phase-data/logs/", REPO_ROOT / "logs" / "pod"),
                 (f"s3://{volume}/logs/", REPO_ROOT / "logs" / "pod" / "workspace")]
    for src, dst in jobs:
        if not args.dry_run:
            dst.mkdir(parents=True, exist_ok=True)
        # --size-only: never re-download a file whose size matches (node files never change);
        # skip the S3 API's hidden multipart staging folder and our temp files.
        r = aws(["s3", "sync", src, str(dst), "--size-only", "--no-progress",
                 "--exclude", ".s3compat_uploads/*", "--exclude", "*.tmp-*",
                 "--exclude", ".fstest/*"], dc, args.dry_run)
        if r.returncode != 0:
            print(f"FAILED: {src} -> {dst} (exit {r.returncode})")
            ok = False
    if args.dry_run:
        return 0
    for run in args.run:
        d = REPO_ROOT / "data" / "nodes" / run
        files = sorted(p for p in d.glob("t*_c*.parquet"))
        bad = [p.name for p in files if nodeio.validate_node(p)]
        print(f"{run}: {len(files)} node files in {d.relative_to(REPO_ROOT)}, "
              f"{len(bad)} incomplete{': ' + ', '.join(bad[:10]) if bad else ''}")
        ok &= not bad
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
