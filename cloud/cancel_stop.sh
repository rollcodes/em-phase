#!/usr/bin/env bash
# Cancel every pending delayed stop of THIS container (dead-man switches and grace-period stops
# started by deadman.sh or run_block.sh), listed in /workspace/logs/pending_stop.pid as
# "<pid> <kind> <tag>" lines. Only lines with this container's tag are acted on
# (cloud/pending_stops.sh); lines written by another pod or an earlier container are left alone.
# Each stop was started with setsid, so its pid is its process group; the whole group is killed.
#
# Usage:  bash cloud/cancel_stop.sh [--quiet]
# After this the pod does NOT stop by itself: stop it yourself or start a new run_block.sh.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/pending_stops.sh"
QUIET=${1:-}
MINE=$(own_stops)
[ -n "$MINE" ] || { [ "$QUIET" = "--quiet" ] || echo "no pending stops on this container"; exit 0; }
while read -r pid kind; do
  [ -n "$pid" ] || continue
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    echo "cancelled pending stop: pid $pid ($kind)"
  fi
done <<< "$MINE"
drop_stops
echo "[$(date -u +%FT%TZ)] pending stops of $HOST_TAG cancelled (cancel_stop.sh)" >> /workspace/logs/stop.log
