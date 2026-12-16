#!/usr/bin/env bash
# Read-only check of the self-stop setup. Changes nothing, never prints secret values.
#
# Usage:  bash cloud/check_stop.sh
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/pending_stops.sh"

[ -f "$HOME/.emphase_env" ] && . "$HOME/.emphase_env"
if { [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; } && [ -f /etc/rp_environment ]; then
  . /etc/rp_environment
fi

isset() { if [ -n "${!1:-}" ]; then echo "set"; else echo "NOT SET"; fi; }

echo "RUNPOD_POD_ID:   $(isset RUNPOD_POD_ID)"
echo "RUNPOD_API_KEY:  $(isset RUNPOD_API_KEY)"
echo "ALLOW_TERMINATE: ${ALLOW_TERMINATE:-0}"
if ! command -v runpodctl >/dev/null 2>&1; then
  echo "runpodctl: NOT FOUND (stop_pod.sh cannot stop this pod)"
  exit 1
fi
echo "runpodctl: $(command -v runpodctl)"
echo "runpodctl version: $(runpodctl version 2>&1 | head -1 || true)"
for args in "pod stop" "stop pod" "pod delete" "remove pod"; do
  # shellcheck disable=SC2086
  if runpodctl $args --help >/dev/null 2>&1; then r="works"; else r="FAILS"; fi
  echo "runpodctl $args --help: $r"
done
echo "container tag: $HOST_TAG"
if [ -s "$PIDF" ]; then
  echo "pending stops (pid kind):"
  while read -r pid kind tag; do
    [ -n "$pid" ] || continue
    if [ "${tag:-}" != "$HOST_TAG" ]; then
      echo "  $pid $kind (other container ${tag:-untagged}; ignored)"
    elif kill -0 "$pid" 2>/dev/null; then echo "  $pid $kind (alive)"; else echo "  $pid $kind (gone)"; fi
  done < "$PIDF"
else
  echo "pending stops: none"
fi
