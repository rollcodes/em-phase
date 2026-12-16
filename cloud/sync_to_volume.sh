#!/usr/bin/env bash
# Copy the project's data/ and logs/ to the network volume, unless they already live there.
# Stopping a pod wipes the container disk, so stop_pod.sh runs this first on every stop path.
#
# Layout (README §7a): the repo, venv and caches are on the container disk; data/nodes and
# logs/ are symlinks into /workspace/em-phase-data (written there directly). Everything else
# under data/ (adapter cache, probe set) can be downloaded again but is copied anyway.
#
# Usage:  bash cloud/sync_to_volume.sh        (exit 1 if a copy failed)
# Plain `cp -r -u`: /workspace is fuse.geesefs, which refuses chmod, so nothing that
# preserves modes (rsync -a, cp -a, tar -p) is used.
set -u
[ -f "$HOME/.emphase_env" ] && . "$HOME/.emphase_env"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ=${EMPHASE_DIR:-"$(cd "$SCRIPT_DIR/.." && pwd)"}
DEST=${EMPHASE_VOL_DATA:-/workspace/em-phase-data}
rc=0
for d in data logs; do
  src="$PROJ/$d"
  [ -e "$src" ] || continue
  case "$(readlink -f "$src")" in
    /workspace/*) echo "sync: $d/ is on the volume already ($(readlink -f "$src"))"; continue ;;
  esac
  mkdir -p "$DEST/$d" || { rc=1; continue; }
  if cp -r -u "$src/." "$DEST/$d/"; then
    echo "sync: copied $src -> $DEST/$d"
  else
    echo "sync: COPY FAILED for $src"; rc=1
  fi
done
exit $rc
