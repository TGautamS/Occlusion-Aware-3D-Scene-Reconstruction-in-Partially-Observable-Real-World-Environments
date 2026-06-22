#!/usr/bin/env bash
set -euo pipefail

# The user's repository is checked out directly at /home/lodestargpu/Gautam/occ3d.
PROJECT_ROOT="${PROJECT_ROOT:-/home/lodestargpu/Gautam/occ3d}"
OLD_ROOT="${OLD_ROOT:-$PROJECT_ROOT/Pointcept-v1.5.1}"
CLEAN_ROOT="${CLEAN_ROOT:-$PROJECT_ROOT/Pointcept-v1.5.1-clean}"
FORCE_RECREATE="${FORCE_RECREATE:-0}"
PATCHER="$PROJECT_ROOT/pointcept_integration/patch_pointcept_ptv3_only.py"

if [[ ! -f "$PATCHER" ]]; then
  echo "Missing PTv3 patch helper: $PATCHER" >&2
  echo "Run this script from the updated project checkout at: $PROJECT_ROOT" >&2
  exit 1
fi

if [[ -e "$CLEAN_ROOT" ]]; then
  if [[ "$FORCE_RECREATE" != "1" ]]; then
    echo "Clean target already exists: $CLEAN_ROOT" >&2
    echo "Set FORCE_RECREATE=1 to remove and recreate it." >&2
    exit 2
  fi
  rm -rf "$CLEAN_ROOT"
fi

git clone --branch v1.5.1 --depth 1 \
  https://github.com/Pointcept/Pointcept.git \
  "$CLEAN_ROOT"

TAG="$(git -C "$CLEAN_ROOT" describe --tags --exact-match)"
if [[ "$TAG" != "v1.5.1" ]]; then
  echo "Unexpected checkout tag: $TAG" >&2
  exit 3
fi

# These imports are not present in the official v1.5.1 files. Their presence
# indicates a mixed/newer checkout and would reintroduce PEFT/pointops problems.
if grep -q "from peft" "$CLEAN_ROOT/pointcept/models/default.py"; then
  echo "ERROR: clean v1.5.1 default.py unexpectedly imports peft" >&2
  exit 4
fi
if grep -q "pointcept.engines.hooks" "$CLEAN_ROOT/pointcept/models/modules.py"; then
  echo "ERROR: clean v1.5.1 modules.py unexpectedly imports engine hooks" >&2
  exit 5
fi

OLD_CKPT="$OLD_ROOT/pretrained/scannet-semseg-pt-v3m1-1-ppt-extreme/model/model_best.pth"
NEW_CKPT="$CLEAN_ROOT/pretrained/scannet-semseg-pt-v3m1-1-ppt-extreme/model/model_best.pth"
if [[ -f "$OLD_CKPT" ]]; then
  mkdir -p "$(dirname "$NEW_CKPT")"
  cp -a "$OLD_CKPT" "$NEW_CKPT"
  echo "Copied checkpoint to clean clone."
else
  echo "Checkpoint not found at: $OLD_CKPT"
  echo "Download it later with the hf CLI."
fi

# Reuse the downloaded CLIP weights when available.
if [[ -d "$OLD_ROOT/.cache/clip" ]]; then
  mkdir -p "$CLEAN_ROOT/.cache"
  cp -a "$OLD_ROOT/.cache/clip" "$CLEAN_ROOT/.cache/"
  echo "Copied CLIP cache to clean clone."
fi

python "$PATCHER" --pointcept-root "$CLEAN_ROOT"

find "$CLEAN_ROOT/pointcept" -type d -name '__pycache__' -prune -exec rm -rf {} +

cat <<EOF

Clean Pointcept v1.5.1 is ready:
  $CLEAN_ROOT

Use it for all remaining commands:
  export PROJECT_ROOT="$PROJECT_ROOT"
  export POINTCEPT_ROOT="$CLEAN_ROOT"
  export PYTHONPATH="$CLEAN_ROOT"

Checkpoint expected at:
  $NEW_CKPT
EOF
