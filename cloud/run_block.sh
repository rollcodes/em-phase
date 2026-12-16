#!/usr/bin/env bash
# Run E2, E4, E6 or E2w blocks in the background (setsid + nohup), one after the other, then stop the
# pod. Returns at once; you can log out.
#
# Usage:  bash cloud/run_block.sh [--experiment e2|e4|e6|e2w] --blocks BLOCK[,BLOCK...] [--max-hours H]
#                                 [--stop-after-min M] [-- extra args for the Python script]
#   e.g.  bash cloud/run_block.sh --blocks medical:5,medical:1 --max-hours 3 --stop-after-min 30
#         bash cloud/run_block.sh --experiment e4 --blocks medical --max-hours 21 --stop-after-min 0
#         bash cloud/run_block.sh --experiment e6 --blocks medical --max-hours 6 --stop-after-min 0
#         bash cloud/run_block.sh --experiment e2w --blocks p1 --max-hours 7 --stop-after-min 60
#
# --experiment      e2 (default): blocks are RUN:C pairs, each e2_kl_speed.py --run RUN --c C.
#                   e4: blocks are RUN names, each e4_grid.py --run RUN (the whole E4 grid of
#                   that run in the pre-registered order: c = 5, 1, 3, 8, 2, 13, 20, then t).
#                   e6: blocks are RUN names, each e6_grid.py --run RUN (phase 1: W's cells and
#                   t = 60, 100, 190, 200 at c = 8, 13, 20; phase 2: the rest; in each phase the
#                   L files, then R nodes by k, c, t; README §5 "E6"). Extra args (after --) go to
#                   e6_grid.py, e.g. -- --nodes r1:185:20 r1:140:8 for the two-node smoke test.
#                   e2w: blocks are phases p1, p2, each e2w_score.py --phase N (README §10, E2w:
#                   medical c = 1; the shortcut gate first, then offsets 0-7 or 8-19). The
#                   launch check is scripts/e2w_sources.py (the 95 E2 source files against
#                   data/e2w/e2_sources.json); E2w writes no E2, E4 or E6 file.
# --blocks          run in the given order; stops at the first block that fails.
# --max-hours H     dead-man switch: at launch a background `sleep`, then cloud/stop_pod.sh, is
#                   started (it fires even if the shell or Python hangs), and every Python call
#                   is wrapped in `timeout` so that it ends before the deadline.
# --stop-after-min  grace period (default 0): after the last block (also after a failure) the
#                   pod stops M minutes later, so you can copy data and launch the next block.
#                   0 stops at once.
#
# Pending stops are recorded in /workspace/logs/pending_stop.pid ("<pid> <kind> <tag>", tag =
# this container, cloud/pending_stops.sh). A new run_block.sh cancels this container's pending
# stops before starting its own; cloud/cancel_stop.sh cancels them on request. Lines of other
# containers are never acted on. Logs: /workspace/logs/<experiment>_<blocks>_<timestamp>.log,
# stop attempts in stop.log, node progress in <project>/logs/<experiment>_<run>.jsonl.
set -euo pipefail

VOL=/workspace
LOG_DIR="$VOL/logs"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/pending_stops.sh"  # PIDF, HOST_TAG, record_stop, drop_stops
PROJ_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
[ -f "$HOME/.emphase_env" ] && . "$HOME/.emphase_env"
mkdir -p "$LOG_DIR"

usage() { sed -n '2,30p' "$0"; exit 2; }

if [ "${1:-}" != "--inner" ]; then
  # ------------------------------------------------------------ outer: validate and launch
  BLOCKS=""; MAX_HOURS=""; STOP_AFTER_MIN=0; EXTRA=(); EXPERIMENT=e2
  while [ $# -gt 0 ]; do
    case "$1" in
      --experiment) EXPERIMENT=${2:?}; shift 2 ;;
      --blocks) BLOCKS=${2:?}; shift 2 ;;
      --max-hours) MAX_HOURS=${2:?}; shift 2 ;;
      --stop-after-min) STOP_AFTER_MIN=${2:?}; shift 2 ;;
      --) shift; EXTRA=("$@"); break ;;
      -h|--help) usage ;;
      *) echo "unknown argument: $1" >&2; usage ;;
    esac
  done
  [ -n "$BLOCKS" ] || { echo "--blocks is required" >&2; usage; }
  case "$EXPERIMENT" in
    e2) BLOCK_RE='^[a-z]+:[0-9]+(\.[0-9]+)?$'; BLOCK_FORM="RUN:C" ;;
    e4|e6) BLOCK_RE='^[a-z]+$'; BLOCK_FORM="RUN" ;;
    e2w) BLOCK_RE='^p[12]$'; BLOCK_FORM="p1 or p2" ;;
    *) echo "bad --experiment '$EXPERIMENT' (want e2, e4, e6 or e2w)" >&2; exit 2 ;;
  esac
  for b in ${BLOCKS//,/ }; do
    [[ "$b" =~ $BLOCK_RE ]] || { echo "bad block '$b' (want $BLOCK_FORM for $EXPERIMENT)" >&2; exit 2; }
  done
  if [ -n "$MAX_HOURS" ] && ! [[ "$MAX_HOURS" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "bad --max-hours '$MAX_HOURS'" >&2; exit 2
  fi
  [[ "$STOP_AFTER_MIN" =~ ^[0-9]+$ ]] || { echo "bad --stop-after-min '$STOP_AFTER_MIN'" >&2; exit 2; }
  # Match only a Python process running the script (not a shell whose command line mentions it).
  if pgrep -f '^[^ ]*python[0-9.]* ([^ ]+ )*scripts/(e2_kl_speed|e4_grid|e6_grid|e2w_score)\.py' >/dev/null 2>&1; then
    echo "an e2_kl_speed.py, e4_grid.py, e6_grid.py or e2w_score.py process is still running; not starting a second one" >&2
    exit 1
  fi
  [ -x "$PROJ_DIR/.venv/bin/python" ] || { echo "no venv at $PROJ_DIR/.venv: run cloud/setup.sh" >&2; exit 1; }
  # Session-start check (README §7a): node listing vs log, foreign locks. Never launch on a
  # mismatch or while another pod may be working on the same (run, c).
  # E4 reuses E2's nodes, so an E4 launch checks both. E6 writes no E2 or E4 file and reads only
  # the 84 E4 files of its L arm, which the E6 preflight checks by sha256 (all must be present and
  # unchanged; other E4 files and the E2/E4 logs may be absent from the volume), so an E6 launch
  # runs the E6 check only.
  RUNS=$(for b in ${BLOCKS//,/ }; do echo "${b%%:*}"; done | sort -u)
  if [ "$EXPERIMENT" = e2w ]; then  # E2w reads only the 95 E2 c = 1 files: check them, nothing else
    RUNS=""
    if ! (cd "$PROJ_DIR" && "$PROJ_DIR/.venv/bin/python" scripts/e2w_sources.py); then
      echo "E2w source check failed: not launching" >&2
      exit 1
    fi
  fi
  CHECKS="e2"; [ "$EXPERIMENT" = e4 ] && CHECKS="e2 e4"
  [ "$EXPERIMENT" = e6 ] && CHECKS="e6"
  for R in $RUNS; do
    for X in $CHECKS; do
      if ! (cd "$PROJ_DIR" && "$PROJ_DIR/.venv/bin/python" scripts/preflight_nodes.py --run "$R" --experiment "$X"); then
        echo "preflight ($X) failed for $R: not launching" >&2
        exit 1
      fi
    done
  done
  bash "$SCRIPT_DIR/cancel_stop.sh" --quiet
  LOG="$LOG_DIR/${EXPERIMENT}_${BLOCKS//[,:]/-}_$(date -u +%Y%m%dT%H%M%SZ).log"
  setsid nohup bash "$0" --inner "$EXPERIMENT" "$BLOCKS" "${MAX_HOURS:-0}" "$STOP_AFTER_MIN" \
    "${EXTRA[@]}" > "$LOG" 2>&1 < /dev/null &
  echo "started ${EXPERIMENT^^} blocks $BLOCKS in the background (pid $!); max-hours" \
       "${MAX_HOURS:-none}, stop-after-min $STOP_AFTER_MIN"
  echo "log: $LOG    follow: tail -f $LOG"
  exit 0
fi

# ---------------------------------------------------------------- inner (under setsid nohup)
shift
EXPERIMENT=$1; BLOCKS=$2; MAX_HOURS=$3; STOP_AFTER_MIN=$4; shift 4
ts() { date -u +%FT%TZ; }
START=$(date +%s)
DEADLINE=""
DEADMAN=""

delayed_stop() {  # delayed_stop <seconds> <kind> <reason>: background, cancellable
  setsid bash -c "sleep $1; exec bash '$SCRIPT_DIR/stop_pod.sh' '$3'" > /dev/null 2>&1 < /dev/null &
  record_stop "$!" "$2"
  echo "$!"
}

if [ "$MAX_HOURS" != "0" ]; then
  SECS=$(awk -v h="$MAX_HOURS" 'BEGIN { printf "%d", h * 3600 }')
  DEADLINE=$((START + SECS))
  DEADMAN=$(delayed_stop "$SECS" deadman "dead-man switch (--max-hours $MAX_HOURS)")
  echo "[$(ts)] dead-man switch: pod stops at $(date -u -d "@$DEADLINE" +%FT%TZ) (pid $DEADMAN)"
fi

finish() {
  status=$?
  trap - EXIT
  echo "[$(ts)] blocks finished with exit status $status after $(( ($(date +%s) - START) / 60 )) min"
  if [ -n "$DEADMAN" ]; then
    kill -TERM -- "-$DEADMAN" 2>/dev/null || true
    drop_stops "$DEADMAN"
  fi
  if [ "$STOP_AFTER_MIN" -gt 0 ]; then
    pid=$(delayed_stop $((STOP_AFTER_MIN * 60)) grace "grace period after blocks $BLOCKS (status $status)")
    echo "[$(ts)] pod stops in $STOP_AFTER_MIN min (pid $pid); cancel: bash cloud/cancel_stop.sh;" \
         "a new run_block.sh replaces it"
  else
    bash "$SCRIPT_DIR/stop_pod.sh" "after blocks $BLOCKS (status $status)"
  fi
}
trap finish EXIT
trap 'exit 143' TERM INT HUP

export PYTHONUNBUFFERED=1
cd "$PROJ_DIR"
echo "[$(ts)] ${EXPERIMENT^^} blocks=$BLOCKS max_hours=$MAX_HOURS stop_after_min=$STOP_AFTER_MIN args=$*" \
     "commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true

# Node files are written atomically and skipped when complete, so a rerun resumes.
for b in ${BLOCKS//,/ }; do
  if [ "$EXPERIMENT" = e4 ]; then
    CMD=("$PROJ_DIR/.venv/bin/python" scripts/e4_grid.py --run "$b" --device cuda --dtype bf16 "$@")
  elif [ "$EXPERIMENT" = e6 ]; then
    CMD=("$PROJ_DIR/.venv/bin/python" scripts/e6_grid.py --run "$b" --device cuda --dtype bf16 "$@")
  elif [ "$EXPERIMENT" = e2w ]; then
    CMD=("$PROJ_DIR/.venv/bin/python" scripts/e2w_score.py --phase "${b#p}" --device cuda --dtype bf16 "$@")
  else
    R=${b%%:*}; C=${b#*:}
    CMD=("$PROJ_DIR/.venv/bin/python" scripts/e2_kl_speed.py --run "$R" --c "$C" --device cuda
         --dtype bf16 "$@")
  fi
  if [ -n "$DEADLINE" ]; then
    LEFT=$((DEADLINE - $(date +%s) - 120))  # leave 2 min for the timeout's kill
    if [ "$LEFT" -le 60 ]; then
      echo "[$(ts)] no time left before the dead-man deadline; skipping $b and the rest"
      exit 124
    fi
    CMD=(timeout --signal=TERM --kill-after=60 "${LEFT}s" "${CMD[@]}")
  fi
  echo "[$(ts)] block $b: ${CMD[*]}"
  "${CMD[@]}"
  echo "[$(ts)] block $b done"
done
echo "[$(ts)] all blocks done"
