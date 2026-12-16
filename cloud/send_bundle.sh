#!/usr/bin/env bash
# Laptop side of the token-free setup: bundle the repository's branch and copy it to the pod.
#
# Usage (Git Bash or WSL, anywhere inside the repo):
#   bash em-phase/cloud/send_bundle.sh <ip> <port> [branch]
# Then on the pod:
#   bash /workspace/bootstrap/cloud/setup.sh --bundle /root/em-phase.bundle <repo-url>
#
# The bundle holds the full history of <branch> (default main). It must equal what is pushed
# to GitHub (origin/<branch>), so the pod runs exactly the published commit; the script refuses
# otherwise. No token is involved: the pod clones from the bundle and only records the GitHub
# URL as `origin`.
set -euo pipefail
IP=${1:?usage: send_bundle.sh <ip> <port> [branch]}
PORT=${2:?usage: send_bundle.sh <ip> <port> [branch]}
BRANCH=${3:-main}
KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
TOP=$(git rev-parse --show-toplevel)
cd "$TOP"
git fetch -q origin "$BRANCH"
LOCAL=$(git rev-parse "$BRANCH"); REMOTE=$(git rev-parse "origin/$BRANCH")
if [ "$LOCAL" != "$REMOTE" ]; then
  echo "error: $BRANCH ($LOCAL) differs from origin/$BRANCH ($REMOTE); push first" >&2
  exit 1
fi
OUT=$(mktemp -d)/em-phase.bundle
git bundle create "$OUT" "$BRANCH"
git bundle verify -q "$OUT"
scp -q -o BatchMode=yes -P "$PORT" -i "$KEY" "$OUT" "root@$IP:/root/em-phase.bundle"
ssh -o BatchMode=yes -p "$PORT" -i "$KEY" "root@$IP" "mkdir -p /workspace/bootstrap/cloud"
# Files one by one: `scp -r` of a directory tries to chmod it, which the volume refuses.
scp -q -o BatchMode=yes -P "$PORT" -i "$KEY" "$TOP"/em-phase/cloud/*.sh "root@$IP:/workspace/bootstrap/cloud/"
echo "sent $BRANCH at $(git log -1 --format='%h %s' "$BRANCH") as /root/em-phase.bundle," \
     "and cloud/ to /workspace/bootstrap/cloud/"
rm -f "$OUT"
