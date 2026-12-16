#!/usr/bin/env bash
# Copy one E2w phase back to the laptop and validate it (docs/e2w_runbook.md, steps 4 and 6).
# Run on the LAPTOP:
#
#   bash <E2W>/em-phase/cloud/fetch_e2w.sh <IP> <PORT> <PHASE> <DATA_ROOT> [--stop]
#
# <DATA_ROOT>: the main checkout's em-phase/ (holds data/nodes/medical/ and receives
# data/nodes/medical_e2w/). Steps (any failed check stops the script and leaves the pod up with a
# 60-min dead-man, so it cannot idle for long):
#   1. pod: 60-min dead-man (a later run_block.sh replaces it); count the phase's files and node
#      events; write a size listing /workspace/logs/e2w_p<PHASE>_listing.txt;
#   2. scp the phase's files to data/incoming/e2w/p<PHASE>/, the E2w log and gate reports to
#      logs/pod/, and /workspace/logs/ whole to logs/pod/workspace/;
#   3. compare names and bytes with the pod's listing;
#   4. add the files to data/nodes/medical_e2w/ with cp -n (never overwrites);
#   5. validate every file of the phase on the laptop (e2w_score.py --validate: sources against
#      the manifest, metadata, token counts, finite log-probs <= 0, and in phase 1 the
#      reproduction of E2's stored values);
#   6. with --stop: stop the pod from its own shell.
set -euo pipefail
IP=${1:?usage: fetch_e2w.sh <ip> <port> <phase> <data-root> [--stop]}
PORT=${2:?}
PHASE=${3:?}
DATA_ROOT=$(cd "${4:?}" && pwd)
STOP=0; [ "${5:-}" = "--stop" ] && STOP=1
[[ "$PHASE" =~ ^[12]$ ]] || { echo "phase must be 1 or 2" >&2; exit 2; }
E2W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -p "$PORT" -i "$KEY" "root@$IP")
SCP=(scp -q -o BatchMode=yes -P "$PORT" -i "$KEY")
EXPECT=95
PAT="*_c1.e2w-p${PHASE}.parquet"
cd "$DATA_ROOT"
[ -d data/nodes/medical ] || { echo "no data/nodes/medical under $DATA_ROOT" >&2; exit 2; }

echo "== 1. pod: dead-man, counts, listing"
"${SSH[@]}" "bash /workspace/bootstrap/cloud/deadman.sh 60 'E2w copy session (phase $PHASE)'"
COUNTS=$("${SSH[@]}" "D=/workspace/em-phase-data
  echo \"files \$(ls \$D/nodes/medical_e2w | grep -c 'e2w-p${PHASE}\.parquet\$')\"
  echo \"events \$(grep '\"event\": \"node\"' \$D/logs/e2w_medical.jsonl | grep -c '\"phase\": ${PHASE},')\"
  echo \"moved_aside \$(ls \$D/nodes/medical_e2w | grep -c '\.bad-' || true)\"
  find \$D/nodes/medical_e2w -maxdepth 1 -name '$PAT' -printf '%s %f\n' | sort -k2 > /workspace/logs/e2w_p${PHASE}_listing.txt
  awk '{s+=\$1} END {print \"listing\", NR, s}' /workspace/logs/e2w_p${PHASE}_listing.txt
  grep '\"event\": \"gate\"' \$D/logs/e2w_medical.jsonl | tail -1 | cut -c1-400")
echo "$COUNTS"
get() { echo "$COUNTS" | awk -v k="$1" '$1 == k {print $2}'; }
[ "$(get files)" = "$EXPECT" ] || { echo "phase $PHASE files $(get files) != $EXPECT: not copying; the pod stays up (dead-man 60 min)"; exit 1; }

echo "== 2. copy"
IN="data/incoming/e2w/p$PHASE"
[ -e "$IN" ] && { echo "$IN exists: move it away first" >&2; exit 1; }
mkdir -p "$IN" logs/pod/workspace
"${SCP[@]}" "root@$IP:/workspace/em-phase-data/nodes/medical_e2w/$PAT" "$IN/"
"${SCP[@]}" "root@$IP:/workspace/em-phase-data/logs/e2w_medical.jsonl" logs/pod/
"${SCP[@]}" "root@$IP:/workspace/em-phase-data/logs/e2w_gate_p*.json" logs/pod/
"${SCP[@]}" -r "root@$IP:/workspace/logs/." logs/pod/workspace/

echo "== 3. compare"
if find "$IN" -maxdepth 1 -name "$PAT" -printf '%s %f\n' | sort -k2 | diff - "logs/pod/workspace/e2w_p${PHASE}_listing.txt"; then
  echo "names and bytes equal to the pod's listing ($EXPECT files)"
else
  echo "listing differs: not adding files; the pod stays up (dead-man 60 min)"; exit 1
fi

echo "== 4. add (cp -n)"
mkdir -p data/nodes/medical_e2w
before=$(ls data/nodes/medical_e2w | grep -c "e2w-p${PHASE}\.parquet$" || true)
cp -n "$IN"/*.parquet data/nodes/medical_e2w/
after=$(ls data/nodes/medical_e2w | grep -c "e2w-p${PHASE}\.parquet$" || true)
echo "data/nodes/medical_e2w: phase $PHASE files $before -> $after"

echo "== 5. validate on the laptop"
uv run --project "$E2W" python "$E2W/scripts/e2w_score.py" --phase "$PHASE" --validate --root "$DATA_ROOT"

if [ $STOP = 1 ]; then
  echo "== 6. stop the pod"
  "${SSH[@]}" 'bash /workspace/bootstrap/cloud/stop_pod.sh "E2w copy done"' || true
  echo "check the RunPod console that the pod is stopped"
fi
