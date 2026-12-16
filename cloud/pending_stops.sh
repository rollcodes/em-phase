# Sourced (not run) by deadman.sh, run_block.sh, cancel_stop.sh and check_stop.sh.
#
# Pending delayed stops are listed in /workspace/logs/pending_stop.pid, one "<pid> <kind> <tag>"
# line each. The file is on the volume, so a later pod (or the same pod after a restart) sees
# lines written by an earlier container, whose pids mean nothing here and may by now belong to
# an unrelated process. Every line therefore records this container's tag, and the scripts act
# only on lines whose tag equals the current one. Lines of other containers, and old lines
# without a tag, are never killed and never removed (another pod may share the volume).
#
# The tag is the host name, the kernel boot id and the start time of PID 1 (in clock ticks
# since boot): a restarted container can keep its host name, but its PID 1 starts again.

PIDF=${PENDING_STOPS_FILE:-/workspace/logs/pending_stop.pid}  # override for tests only
_pid1_start() {  # field 22 of /proc/1/stat; the command name (field 2) may contain spaces
  sed 's/.*) //' "${1:-/proc/1/stat}" 2>/dev/null | awk '{print $20}'
}
HOST_TAG="$(hostname 2>/dev/null || echo unknown)/$(cut -c1-8 /proc/sys/kernel/random/boot_id 2>/dev/null || echo noboot)/$(_pid1_start || true)"

# record_stop <pid> <kind>
record_stop() {
  mkdir -p "$(dirname "$PIDF")"
  echo "$1 $2 $HOST_TAG" >> "$PIDF"
}

# own_stops: print "<pid> <kind>" for this container's lines
own_stops() {
  [ -s "$PIDF" ] || return 0
  awk -v t="$HOST_TAG" 'NF >= 3 && $3 == t { print $1, $2 }' "$PIDF"
}

# drop_stops [pid]: remove this container's line for <pid>, or all its lines; keep the rest
drop_stops() {
  [ -f "$PIDF" ] || return 0
  awk -v t="$HOST_TAG" -v p="${1:-}" '!(NF >= 3 && $3 == t && (p == "" || $1 == p))' \
    "$PIDF" > "$PIDF.tmp" 2>/dev/null || true
  mv -f "$PIDF.tmp" "$PIDF"
}
