#!/usr/bin/env bash
# Start a cancellable delayed stop: after M minutes, cloud/stop_pod.sh runs. For interactive
# work without run_block.sh (setup, the smoke test, waiting for a decision). Registered in
# /workspace/logs/pending_stop.pid with this container's tag (cloud/pending_stops.sh), so
# run_block.sh on this container replaces it and cancel_stop.sh cancels it.
#
# Usage:  bash cloud/deadman.sh <minutes> [reason]
set -euo pipefail
MIN=${1:?usage: deadman.sh <minutes> [reason]}
[[ "$MIN" =~ ^[0-9]+$ ]] || { echo "minutes must be an integer" >&2; exit 2; }
REASON=${2:-"deadman.sh $MIN min"}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/pending_stops.sh"
mkdir -p /workspace/logs
setsid bash -c "sleep $((MIN * 60)); exec bash '$SCRIPT_DIR/stop_pod.sh' '$REASON'" \
  > /dev/null 2>&1 < /dev/null &
record_stop "$!" deadman
echo "pod stops at $(date -u -d "+$MIN min" +%FT%TZ) unless cancelled (pid $!;" \
     "bash cloud/cancel_stop.sh, or a new run_block.sh replaces it)"
