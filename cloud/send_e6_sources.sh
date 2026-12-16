#!/usr/bin/env bash
# Put the E4 files the E6 L arm is scored from on the pod's global volume (runbook
# docs/e6_runbook.md, step 1b). Run on the LAPTOP from em-phase/:
#
#   bash cloud/send_e6_sources.sh <IP> <PORT>
#
# The files: the E4 nodes at E6's 48 (t, c), i.e. 48 node files plus E2's three E4 parts
# (top-up, t- and c-neighbour scores) for each of the 12 reused nodes at c = 5: 84 files, about
# 9 MB (scripts/e6_e4_hashes.py --list-l-sources). Steps (any failed check stops the script):
#   1. laptop: check the 84 files against data/e6/e4_hashes.json (--l-sources), list them and
#      pack them into one tar;
#   2. scp the tar and the list to the pod's container disk (/root);
#   3. pod: unpack into /root/e6_l_sources/; for each file, copy it to the volume
#      (/workspace/em-phase-data/nodes/medical/, which the repo's data/nodes points to) if it is
#      absent there, or compare it (cmp) if it is present. Nothing on the volume is overwritten;
#      a differing file is reported and the script exits 1 (tell Philip).
# Afterwards, on the pod: uv run python scripts/e6_e4_hashes.py --l-sources   (84 of 84: OK).
# Starts, stops or resizes nothing; only ssh/scp to a pod that is already running.
set -euo pipefail
IP=${1:?usage: send_e6_sources.sh <ip> <port>}
PORT=${2:?usage: send_e6_sources.sh <ip> <port>}
KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$PORT" -i "$KEY" "root@$IP")
SCP=(scp -q -o BatchMode=yes -P "$PORT" -i "$KEY")
EXPECT=84
[ -d data/nodes/medical ] && [ -f pyproject.toml ] || { echo "run from em-phase/" >&2; exit 2; }

echo "== 1. laptop: check against the manifest, list, pack"
uv run python scripts/e6_e4_hashes.py --l-sources
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
uv run python scripts/e6_e4_hashes.py --list-l-sources | tr -d '\r' > "$TMP/e6_l_sources.txt"
n=$(grep -c . "$TMP/e6_l_sources.txt")
[ "$n" = "$EXPECT" ] || { echo "$n files listed, expected $EXPECT" >&2; exit 1; }
tar -cf "$TMP/e6_l_sources.tar" -T "$TMP/e6_l_sources.txt"
echo "packed $n files ($(du -k "$TMP/e6_l_sources.tar" | cut -f1) KiB)"

echo "== 2. copy to the pod"
"${SCP[@]}" "$TMP/e6_l_sources.tar" "$TMP/e6_l_sources.txt" "root@$IP:/root/"

echo "== 3. pod: add the files that are absent, compare the ones that are present"
"${SSH[@]}" 'bash -s' <<'EOF'
set -euo pipefail
D=/workspace/em-phase-data/nodes/medical
S=/root/e6_l_sources
rm -rf "$S"; mkdir -p "$S" "$D"
tar --no-same-owner -xf /root/e6_l_sources.tar -C "$S"   # root would restore the laptop's uid, which the container refuses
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
done < /root/e6_l_sources.txt
echo "pod: copied $new, already on the volume and identical $same, differing or missing $bad"
[ "$bad" = 0 ] || { echo "not OK: nothing was overwritten; tell Philip"; exit 1; }
EOF
echo "== next, on the pod: . ~/.emphase_env; cd \$EMPHASE_DIR; uv run python scripts/e6_e4_hashes.py --l-sources"
