#!/usr/bin/env bash
# Fast-forward the pod's checkout, with GH_TOKEN passed through the same one-off credential
# helper as setup.sh (never stored, never printed).
#
# Usage (default, no token): laptop  bash em-phase/cloud/send_bundle.sh <ip> <port>
#                            pod     bash cloud/pull.sh --bundle /root/em-phase.bundle
# Fallback (token):  read -s GH_TOKEN; export GH_TOKEN; bash cloud/pull.sh [branch]; unset GH_TOKEN
set -euo pipefail
export GIT_TERMINAL_PROMPT=0
REPO_DIR=/root/em-phase   # container disk (README §7a, layout)
if [ "${1:-}" = "--bundle" ]; then
  B=${2:?--bundle needs a path}; BRANCH=${3:-main}
  git -C "$REPO_DIR" bundle verify -q "$B"
  git -C "$REPO_DIR" pull --ff-only "$B" "$BRANCH"
  git -C "$REPO_DIR" log -1 --oneline
  exit 0
fi
BRANCH=${1:-main}
: "${GH_TOKEN:?GH_TOKEN is not set (read -s GH_TOKEN; export GH_TOKEN)}"
git -C "$REPO_DIR" -c credential.helper= \
    -c credential.helper='!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' \
    pull --ff-only origin "$BRANCH"
git -C "$REPO_DIR" log -1 --oneline
