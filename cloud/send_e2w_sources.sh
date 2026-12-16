#!/usr/bin/env bash
# Put the 95 E2 node files E2w scores (medical, c = 1, t = 0..470) on the pod's global volume
# (docs/e2w_runbook.md, step 2). Run on the LAPTOP:
#
#   bash <E2W>/em-phase/cloud/send_e2w_sources.sh <IP> <PORT> <DATA_ROOT>
#
# <E2W>: the e2w worktree (this script's repo; its venv runs the manifest check).
# <DATA_ROOT>: the em-phase/ directory whose data/nodes/medical/ holds E2's files (the main
# checkout). Steps (any failed check stops the script):
#   1. laptop: check the 95 files against data/e2w/e2_sources.json, pack them into one tar;
#   2. scp the tar and the list to the pod's container disk (/root);
#   3. pod: unpack into /root/e2w_sources/; copy each file to the volume
#      (/workspace/em-phase-data/nodes/medical/) if absent, or compare it (cmp) if present.
#      Nothing on the volume is overwritten; a differing file ends the script with exit 1.
# Starts, stops or resizes nothing; only ssh/scp to a pod that is already running.
set -euo pipefail
IP=${1:?usage: send_e2w_sources.sh <ip> <port> <data-root>}
PORT=${2:?usage: send_e2w_sources.sh <ip> <port> <data-root>}
DATA_ROOT=$(cd "${3:?usage: send_e2w_sources.sh <ip> <port> <data-root>}" && pwd)
E2W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$PORT" -i "$KEY" "root@$IP")
SCP=(scp -q -o BatchMode=yes -P "$PORT" -i "$KEY")
EXPECT=95
[ -d "$DATA_ROOT/data/nodes/medical" ] || { echo "no data/nodes/medical under $DATA_ROOT" >&2; exit 2; }

echo "== 1. laptop: check against the manifest, list, pack"
uv run --project "$E2W" python "$E2W/scripts/e2w_sources.py" --root "$DATA_ROOT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
uv run --project "$E2W" python "$E2W/scripts/e2w_sources.py" --list | tr -d '\r' > "$TMP/e2w_sources.txt"
n=$(grep -c . "$TMP/e2w_sources.txt")
[ "$n" = "$EXPECT" ] || { echo "$n files listed, expected $EXPECT" >&2; exit 1; }
tar -cf "$TMP/e2w_sources.tar" -C "$DATA_ROOT" -T "$TMP/e2w_sources.txt"
echo "packed $n files ($(du -k "$TMP/e2w_sources.tar" | cut -f1) KiB)"

echo "== 2. copy to the pod"
"${SCP[@]}" "$TMP/e2w_sources.tar" "$TMP/e2w_sources.txt" "root@$IP:/root/"

echo "== 3. pod: add the files that are absent, compare the ones that are present"
"${SSH[@]}" 'bash -s' <<'POD'
set -euo pipefail
D=/workspace/em-phase-data/nodes/medical
S=/root/e2w_sources
rm -rf "$S"; mkdir -p "$S" "$D"
tar --no-same-owner -xf /root/e2w_sources.tar -C "$S"
new=0; same=0; bad=0
while IFS= read -r f; do
  [ -n "$f" ] || continue
  src="$S/$f"; dst="$D/$(basename "$f")"
  if [ ! -f "$src" ]; then echo "NOT IN THE TAR: $f"; bad=$((bad + 1)); continue; fi
  if [ -e "$dst" ]; then
    if cmp -s "$src" "$dst"; then same=$((same + 1)); else echo "DIFFERS ON THE VOLUME: $dst"; bad=$((bad + 1)); fi
  else
    cp "$src" "$dst"
    cmp -s "$src" "$dst" || { echo "COPY CHECK FAILED: $dst"; bad=$((bad + 1)); continue; }
    new=$((new + 1))
  fi
done < /root/e2w_sources.txt
echo "pod: copied $new, already on the volume and identical $same, differing or missing $bad"
[ "$bad" = 0 ] || { echo "not OK: nothing was overwritten; tell Philip"; exit 1; }
POD
echo "== next, on the pod: . ~/.emphase_env; cd \$EMPHASE_DIR; .venv/bin/python scripts/e2w_sources.py"
