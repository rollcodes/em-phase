#!/usr/bin/env bash
# Stop this RunPod pod from inside it; terminate it only if ALLOW_TERMINATE=1 and stopping
# fails. Every attempt is logged to /workspace/logs/stop.log. Never prints secrets.
#
# Usage:  bash cloud/stop_pod.sh [reason]
#
# First: cloud/sync_to_volume.sh (data/ and logs/ to /workspace; the container disk is wiped).
# Stop, in order: `runpodctl pod stop <id>` (current CLI), `runpodctl stop pod <id>` (older
# CLI), REST `POST https://rest.runpod.io/v1/pods/<id>/stop`, GraphQL `podStop`. Then, only
# with ALLOW_TERMINATE=1 (set by setup.sh after confirming data/nodes and logs/ live on
# /workspace), `runpodctl pod delete`, `runpodctl remove pod`, GraphQL `podTerminate`. The API
# key goes to curl as a header on stdin, never on a command line or into a file.
set -u

LOG_DIR=/workspace/logs
LOG="$LOG_DIR/stop.log"
REASON=${1:-manual}
mkdir -p "$LOG_DIR" 2>/dev/null || LOG=/tmp/stop.log

# Project environment (ALLOW_TERMINATE etc.) and RunPod's own environment file, which RunPod
# images write for SSH sessions. Values are only read, never printed.
[ -f "$HOME/.emphase_env" ] && . "$HOME/.emphase_env"
if { [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; } && [ -f /etc/rp_environment ]; then
  . /etc/rp_environment
fi

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log "stop requested (reason: $REASON; ALLOW_TERMINATE=${ALLOW_TERMINATE:-0})"
# 0. Stopping wipes the container disk: put data/ and logs/ on the volume first.
if [ -f "$SCRIPT_DIR/sync_to_volume.sh" ]; then
  sync_out=$(bash "$SCRIPT_DIR/sync_to_volume.sh" 2>&1); sync_rc=$?
  log "sync to volume (exit $sync_rc): $(printf '%s' "$sync_out" | tr '\n' ' ' | cut -c1-400)"
  [ $sync_rc -eq 0 ] || log "WARNING: sync to the volume failed; stopping anyway (node files and logs/ are written to the volume directly)"
else
  log "warning: $SCRIPT_DIR/sync_to_volume.sh not found; no sync"
fi
if [ -z "${RUNPOD_POD_ID:-}" ]; then
  log "RUNPOD_POD_ID is not set: nothing stopped. If this is a pod, IT IS STILL RUNNING."
  exit 1
fi
[ -n "${RUNPOD_API_KEY:-}" ] || log "warning: RUNPOD_API_KEY is not set; the API calls will be refused"

attempt() {  # runpodctl CLI
  command -v runpodctl >/dev/null 2>&1 || { log "runpodctl not found, skipping: $*"; return; }
  log "trying: runpodctl $*"
  local out rc
  out=$(runpodctl "$@" 2>&1); rc=$?
  out=$(printf '%s' "$out" | tr '\n' ' ' | cut -c1-300)
  if [ $rc -eq 0 ]; then
    log "OK (exit 0) with: runpodctl $* -- output: $out"
    exit 0
  fi
  log "failed (exit $rc): runpodctl $* -- output: $out"
}

api() {  # api <label> <curl args...>: key passed as a header on stdin (never on a command line)
  local label=$1; shift
  log "trying: $label"
  local body code
  body=$(printf 'Authorization: Bearer %s\nContent-Type: application/json\n' "${RUNPOD_API_KEY:-}" \
         | curl -sS -m 30 -H @- -w '\n%{http_code}' "$@" 2>&1)
  code=$(printf '%s' "$body" | tail -n1)
  body=$(printf '%s' "$body" | sed '$d' | tr '\n' ' ' | cut -c1-300)
  if [[ "$code" =~ ^2 ]] && ! printf '%s' "$body" | grep -q '"errors"'; then
    log "OK (HTTP $code) with: $label -- response: $body"
    exit 0
  fi
  log "failed (HTTP $code): $label -- response: $body"
}

gql() {  # GraphQL mutation on this pod: gql podStop | podTerminate
  api "GraphQL $1" -X POST https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { $1(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}"
}

# 1. Stop (keeps the pod; the container disk is wiped either way).
attempt pod stop "$RUNPOD_POD_ID"
attempt stop pod "$RUNPOD_POD_ID"
api "REST POST /v1/pods/<id>/stop" -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop"
# GraphQL: the API this pod's key was verified against (2026-11-26, read-only query).
api "GraphQL podStop" -X POST https://api.runpod.io/graphql \
  -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}"
# 2. Terminate, only if allowed (data/ and logs/ confirmed on the volume by setup.sh).
if [ "${ALLOW_TERMINATE:-0}" = "1" ]; then
  attempt pod delete "$RUNPOD_POD_ID"
  attempt remove pod "$RUNPOD_POD_ID"
  gql podTerminate
else
  log "terminate not attempted (ALLOW_TERMINATE is not 1)"
fi
log "ALL STOP ATTEMPTS FAILED: POD STILL RUNNING, stop it in the console."
exit 1
