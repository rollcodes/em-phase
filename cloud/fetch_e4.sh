#!/usr/bin/env bash
# Phase D copy session for E4 (README §7b step 6), run on the LAPTOP from em-phase/:
#
#   bash cloud/fetch_e4.sh <IP> <PORT> [--no-stop]
#
# The pod is a fresh pod with the global volume; nothing is set up on it and only shell
# commands run there. Steps (any failed check stops the script and leaves the pod running,
# with a 60-min dead-man so it cannot idle for long):
#   1. on the pod: start a 60-min dead-man; count node files, E4 parts and node events in the
#      log; write a size listing /workspace/logs/e4_listing.txt;
#   2. scp the medical node directory to data/incoming/e4/, the E4 log to logs/pod/, and
#      /workspace/logs/ to logs/pod/workspace/;
#   3. compare the copied listing (names and bytes) with the pod's; compare every local E2
#      file with the copied one (cmp; none may differ);
#   4. add the new files to data/nodes/medical with `cp -n` (never overwrites anything);
#   5. stop the pod from its own shell (/workspace/bootstrap/cloud/stop_pod.sh), unless
#      --no-stop.
# Then run the laptop checks it prints (preflight --validate for E2 and E4, e4_status).
set -euo pipefail
IP=${1:?usage: fetch_e4.sh <ip> <port> [--no-stop]}
PORT=${2:?usage: fetch_e4.sh <ip> <port> [--no-stop]}
STOP=1; [ "${3:-}" = "--no-stop" ] && STOP=0
KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$PORT" -i "$KEY" "root@$IP")
SCP=(scp -q -o BatchMode=yes -P "$PORT" -i "$KEY")
EXPECT_PARQUET=617   # E2's 190 + 78 top-up + 78 cn + 76 tn parts + 195 new nodes
EXPECT_PARTS=232
EXPECT_EVENTS=273
[ -d data/nodes/medical ] && [ -f pyproject.toml ] || { echo "run from em-phase/" >&2; exit 2; }

echo "== 1. pod: dead-man, counts, listing"
"${SSH[@]}" 'bash /workspace/bootstrap/cloud/deadman.sh 60 "E4 copy session"'
COUNTS=$("${SSH[@]}" 'D=/workspace/em-phase-data
  echo "parquet $(ls $D/nodes/medical | grep -c "\.parquet$")"
  echo "parts $(ls $D/nodes/medical | grep -c "\.e4-[a-z]*\.parquet$")"
  echo "events $(grep -c "\"event\": \"node\"" $D/logs/e4_medical.jsonl)"
  echo "moved_aside $(ls $D/nodes/medical | grep -c "\.bad-" || true)"
  find $D/nodes/medical -maxdepth 1 -name "*.parquet" -printf "%s %f\n" | sort -k2 > /workspace/logs/e4_listing.txt
  awk "{s+=\$1} END {print \"listing\", NR, s}" /workspace/logs/e4_listing.txt
  tail -3 /workspace/logs/stop.log | sed "s/^/stop.log: /"')
echo "$COUNTS"
get() { echo "$COUNTS" | awk -v k="$1" '$1 == k {print $2}'; }
ok=1
[ "$(get parquet)" = "$EXPECT_PARQUET" ] || { echo "parquet files $(get parquet) != $EXPECT_PARQUET"; ok=0; }
[ "$(get parts)" = "$EXPECT_PARTS" ] || { echo "E4 parts $(get parts) != $EXPECT_PARTS"; ok=0; }
[ "$(get events)" = "$EXPECT_EVENTS" ] || { echo "node events $(get events) != $EXPECT_EVENTS"; ok=0; }
[ $ok = 1 ] || { echo "counts differ from a complete E4: not copying; the pod stays up (dead-man 60 min)"; exit 1; }

echo "== 2. copy"
mkdir -p data/incoming/e4 logs/pod/workspace
[ -e data/incoming/e4/medical ] && { echo "data/incoming/e4/medical exists: move it away first" >&2; exit 1; }
"${SCP[@]}" -r "root@$IP:/workspace/em-phase-data/nodes/medical" data/incoming/e4/
"${SCP[@]}" "root@$IP:/workspace/em-phase-data/logs/e4_medical.jsonl" logs/pod/
"${SCP[@]}" -r "root@$IP:/workspace/logs/." logs/pod/workspace/

echo "== 3. compare"
if find data/incoming/e4/medical -maxdepth 1 -name '*.parquet' -printf '%s %f\n' | sort -k2 \
     | diff - logs/pod/workspace/e4_listing.txt; then
  echo "names and bytes equal to the pod's listing ($(get parquet) files)"
else
  echo "listing differs: not adding files; the pod stays up (dead-man 60 min)"; exit 1
fi
n_e2=0
for f in data/nodes/medical/*.parquet; do
  n_e2=$((n_e2 + 1))
  cmp -s "$f" "data/incoming/e4/medical/$(basename "$f")" || { echo "DIFFERS: $f"; ok=0; }
done
[ $ok = 1 ] || { echo "an E2 file differs: not adding files; the pod stays up"; exit 1; }
echo "all $n_e2 local node files identical to the pod's copies"

echo "== 4. add new files (cp -n)"
before=$(ls data/nodes/medical/*.parquet | wc -l)
cp -n data/incoming/e4/medical/*.parquet data/nodes/medical/
after=$(ls data/nodes/medical/*.parquet | wc -l)
echo "data/nodes/medical: $before -> $after parquet files"

if [ $STOP = 1 ]; then
  echo "== 5. stop the pod"
  "${SSH[@]}" 'bash /workspace/bootstrap/cloud/stop_pod.sh "E4 copy done"' || true
  echo "check the RunPod console that the pod is stopped"
fi
echo "== next, on the laptop:"
echo "uv run python scripts/preflight_nodes.py --run medical --validate --log logs/pod/e2_medical.jsonl"
echo "uv run python scripts/preflight_nodes.py --run medical --experiment e4 --validate --log logs/pod/e4_medical.jsonl"
echo "uv run python scripts/e4_status.py --run medical --log logs/pod/e4_medical.jsonl"
