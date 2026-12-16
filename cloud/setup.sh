#!/usr/bin/env bash
# Setup of a RunPod pod (1 x A100 PCIe 80 GB) with the project's network volume at /workspace.
# Safe to rerun: every step is idempotent.
#
# Usage (default, no token): on the laptop  bash em-phase/cloud/send_bundle.sh <ip> <port>
#         then on the pod                   bash /workspace/bootstrap/cloud/setup.sh --bundle /root/em-phase.bundle <repo-url> [branch]
# Fallback (token):  read -s GH_TOKEN; export GH_TOKEN; bash cloud/setup.sh <repo-url> [branch]
#
# --bundle PATH: clone (or fast-forward) from a git bundle made by cloud/send_bundle.sh; no
# token and no network access to GitHub are needed; `origin` is set to <repo-url> for the record.
#
# GH_TOKEN (fine-grained, read-only Contents on this repo) is passed to git through a one-off
# credential helper on the command line (`git -c credential.helper=...`). It is never written
# to .git/config, the volume, the logs or the shell profile, and never printed. The empty
# `credential.helper=` first clears any helper from the image's git config, so no `store`
# helper can save it either.
#
# Layout (2026-11-26): the network volume is fuse.geesefs (object-storage backed) and refuses
# chmod, so git, the venv and uv's Python cannot live on it. Everything that can be downloaded
# again lives on the container disk: repo /root/em-phase (project: its em-phase/ subdirectory),
# venv, uv cache and Python, HF_HOME (the 14B weights). Results live on the volume:
# <project>/data/nodes and <project>/logs are symlinks into /workspace/em-phase-data, and
# cloud/stop_pod.sh copies the rest of data/ there (cloud/sync_to_volume.sh) before any stop,
# because stopping wipes the container disk. Shell logs and stop.log: /workspace/logs.
set -euo pipefail

BUNDLE=""
if [ "${1:-}" = "--bundle" ]; then BUNDLE=${2:?--bundle needs a path}; shift 2; fi
REPO_URL=${1:?usage: setup.sh [--bundle PATH] <repo-url> [branch]}
BRANCH=${2:-main}
VOL=/workspace            # RunPod mounts the network volume here
VOL_DATA="$VOL/em-phase-data"   # node files and project logs (results)
REPO_DIR=/root/em-phase   # container disk
BASE_MODEL=unsloth/Qwen2.5-14B-Instruct
ENV_FILE="$HOME/.emphase_env"   # container disk, per pod; no secrets in it

if [ ! -d "$VOL" ]; then
  echo "error: $VOL does not exist; is the network volume attached?" >&2
  exit 1
fi

export GIT_TERMINAL_PROMPT=0   # never wait at a username/password prompt (it hung a tmux setup once)
if [ -n "$BUNDLE" ]; then
  [ -f "$BUNDLE" ] || { echo "error: bundle $BUNDLE not found (run cloud/send_bundle.sh on the laptop)" >&2; exit 1; }
  VTMP=$(mktemp -d); git -C "$VTMP" init -q   # `git bundle verify` needs some repository
  git -C "$VTMP" bundle verify -q "$BUNDLE" || { echo "error: $BUNDLE is not a valid bundle" >&2; exit 1; }
  rm -rf "$VTMP"
elif [ -z "${GH_TOKEN:-}" ]; then
  echo "error: GH_TOKEN is empty (is /root/.gh_token on this pod?); the repo is private, so the" >&2
  echo "       clone would fail. Export GH_TOKEN and rerun." >&2
  exit 1
fi

gitc() {  # git with the one-off token helper (if GH_TOKEN is set)
  if [ -n "${GH_TOKEN:-}" ]; then
    git -c credential.helper= \
        -c credential.helper='!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' "$@"
  else
    git "$@"
  fi
}

# 0. Caches on the container disk (re-downloaded per pod: the 14B weights are ~30 GB).
export HF_HOME=/root/hf_home
export UV_CACHE_DIR=/root/uv_cache
export UV_PYTHON_INSTALL_DIR=/root/uv_python
export UV_PYTHON_PREFERENCE=only-managed
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$VOL/logs" "$VOL_DATA/nodes" "$VOL_DATA/logs"

# 1. uv (installs to ~/.local/bin, on the container disk: reinstalled per pod).
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

# 2. Repository: clone once, afterwards fast-forward (from the bundle, or from GitHub with the token).
if [ -n "$BUNDLE" ]; then
  if [ -d "$REPO_DIR/.git" ]; then
    git -C "$REPO_DIR" checkout "$BRANCH"
    git -C "$REPO_DIR" pull --ff-only "$BUNDLE" "$BRANCH"
  else
    git clone --branch "$BRANCH" "$BUNDLE" "$REPO_DIR"
  fi
  git -C "$REPO_DIR" remote set-url origin "$REPO_URL"
elif [ -d "$REPO_DIR/.git" ]; then
  gitc -C "$REPO_DIR" fetch origin
  git -C "$REPO_DIR" checkout "$BRANCH"
  gitc -C "$REPO_DIR" pull --ff-only origin "$BRANCH"
else
  gitc clone --branch "$BRANCH" "$REPO_URL" "$REPO_DIR"
fi
if git -C "$REPO_DIR" config --get-regexp '^credential' >/dev/null 2>&1; then
  echo "warning: $REPO_DIR/.git/config has credential settings (not written by this script)"
fi
git -C "$REPO_DIR" log -1 --oneline
if [ -f "$REPO_DIR/em-phase/pyproject.toml" ]; then PROJ_DIR="$REPO_DIR/em-phase"; else PROJ_DIR="$REPO_DIR"; fi
cd "$PROJ_DIR"
echo "project: $PROJ_DIR"
# Results on the volume: data/nodes and logs/ are symlinks into $VOL_DATA.
mkdir -p data
for pair in "data/nodes:$VOL_DATA/nodes" "logs:$VOL_DATA/logs"; do
  link=${pair%%:*}; target=${pair#*:}
  if [ -L "$link" ]; then
    [ "$(readlink -f "$link")" = "$(readlink -f "$target")" ] || { echo "error: $link points elsewhere" >&2; exit 1; }
  elif [ -e "$link" ]; then
    cp -r -u "$link/." "$target/" && rm -rf "$link"   # keep anything written before the switch
    ln -s "$target" "$link"
  else
    ln -s "$target" "$link"
  fi
  echo "$link -> $(readlink -f "$link")"
done

# 3. Environment from uv.lock. On Linux x86_64 the locked torch 2.15.0 is PyPI's default
#    wheel, built for CUDA 13.2 (cuda-toolkit 13.2.2); on Windows the same lock gives the CPU
#    wheel.
uv sync --frozen

# 4. GPU and CUDA versions. torch's CUDA 13.2 build runs on any driver >= 580 (the CUDA 13.0
#    driver) under NVIDIA's minor version compatibility; drivers >= 595 support 13.2 natively.
#    Refuse below 580; warn and continue between 580 and 595.
TORCH_CUDA=$(uv run --frozen python -c "import torch; print(torch.version.cuda or '')")
DRIVER_CUDA=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -1)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
echo "torch $(uv run --frozen python -c 'import torch; print(torch.__version__)'), torch.version.cuda=$TORCH_CUDA, driver $DRIVER (CUDA $DRIVER_CUDA)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [ -z "$TORCH_CUDA" ]; then
  echo "error: torch is a CPU build (torch.version.cuda is None); the pod needs the CUDA wheel" >&2
  exit 1
fi
DRIVER_MAJOR=${DRIVER%%.*}
if ! [[ "$DRIVER_MAJOR" =~ ^[0-9]+$ ]]; then
  echo "error: could not read the driver version from nvidia-smi" >&2
  exit 1
fi
if [ "$DRIVER_MAJOR" -lt 580 ]; then
  echo "error: driver $DRIVER is older than 580 (CUDA 13.0); torch's CUDA $TORCH_CUDA build" >&2
  echo "       needs >= 580. Deploy a pod with CUDA 13.0 or newer (RunPod's CUDA filter)." >&2
  exit 1
elif [ "$DRIVER_MAJOR" -lt 595 ]; then
  echo "warning: driver $DRIVER (CUDA $DRIVER_CUDA) is older than CUDA $TORCH_CUDA's driver;"
  echo "         continuing under NVIDIA's minor version compatibility (>= 580)."
fi
uv run --frozen python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available: check the driver / torch CUDA build"
x = torch.randn(1024, 1024, device="cuda")
assert torch.isfinite(x @ x).all()
print("cuda ok:", torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB")
EOF

# 5. Base model: safetensors, config, tokenizer and generation config only (skipped if cached).
uv run --frozen python - "$BASE_MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], allow_patterns=[
    "*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json"])
print("base model at", path)
EOF

# 6. Probe set (git-ignored; fetched at the pinned commit) and the rendered-prompt reference
#    (committed; its sha256 is checked, and it is re-rendered with the 0.5B tokenizer if missing).
uv run --frozen python scripts/fetch_probe_set.py
uv run --frozen python scripts/write_prompt_example.py

# 7. Results on the volume? Only then may stop_pod.sh terminate the pod (everything on the
#    container disk can be downloaded again). Also the node-file write path on the volume:
#    pyarrow write to a temp name, os.replace, read back (scripts/fstest_volume.py).
under_vol() { case "$(readlink -f "$1")" in "$VOL"/*) return 0 ;; *) return 1 ;; esac; }
ALLOW=1
for path in "$PROJ_DIR/data/nodes" "$PROJ_DIR/logs" "$VOL/logs"; do
  if under_vol "$path"; then echo "on volume: $path -> $(readlink -f "$path")"
  else echo "NOT on volume: $path -> $(readlink -f "$path")"; ALLOW=0; fi
done
if uv run --frozen python scripts/fstest_volume.py "$VOL_DATA/.fstest"; then
  echo "volume write test: PASS"
else
  echo "volume write test: FAIL (ALLOW_TERMINATE=0)"; ALLOW=0
fi

# 7b. Container disk: keep >= 5 GB free (the uv cache is not needed after uv sync).
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
if [ "$(free_gb)" -lt 5 ]; then
  echo "container disk: $(free_gb) GB free < 5 GB; clearing the uv cache"
  uv cache clean
fi
echo "container disk free: $(free_gb) GB"

# 8. Per-pod environment file (container disk), sourced by ~/.bashrc, run_block.sh and
#    stop_pod.sh. No secrets.
cat > "$ENV_FILE" <<EOF
export HF_HOME=$HF_HOME
export UV_CACHE_DIR=$UV_CACHE_DIR
export UV_PYTHON_INSTALL_DIR=$UV_PYTHON_INSTALL_DIR
export UV_PYTHON_PREFERENCE=only-managed
export PATH="\$HOME/.local/bin:\$PATH"
export EMPHASE_DIR=$PROJ_DIR
export EMPHASE_VOL_DATA=$VOL_DATA
export ALLOW_TERMINATE=$ALLOW
EOF
grep -qxF ". $ENV_FILE" "$HOME/.bashrc" 2>/dev/null || echo ". $ENV_FILE" >> "$HOME/.bashrc"
echo "ALLOW_TERMINATE=$ALLOW (written to $ENV_FILE)"

df -h / "$VOL"
echo "setup done. Next: . ~/.emphase_env; bash cloud/check_stop.sh; then the smoke test (README §7a)"
